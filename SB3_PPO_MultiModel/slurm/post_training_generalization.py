"""本地协调：先只查两集群，全部训练和重载完成后再传输并提交泛化测试。"""
import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parents[1]
BOYA = ["ssh", "-p", "19922", "-i", str(Path.home() / ".ssh/id_ed25519_boya"),
        "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "bonan01@117.139.124.77"]
FILES = ("last_model.zip", "experiment.json", "workloads.json", "model_shapes.json", "normalization.json",
         "environment_config.json", "ppo_config.json", "summary.json", "baselines.json")


def remote(ssh, command, data=None, timeout=60):
    return subprocess.run([*ssh, command], input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=timeout, check=True).stdout


def wm2(node, socket):
    return ["ssh", "-S", str(socket), "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            f"2501111916@wm2-{node}.pku.edu.cn"]


def parse_accounting(text):
    records = {}
    for row in csv.reader(io.StringIO(text), delimiter="|"):
        if row and row[0]:
            records[row[0]] = {"job_id": row[0], "state": row[1], "exit_code": row[2]}
    return records


def check(launch, run_name, login_socket, variants="ABCD"):
    jobs = {}
    for cluster, cluster_variants, ssh in (("boya", "AB", BOYA), ("wm2", "CD", wm2("login", login_socket))):
        config = launch[cluster]
        directory = f"{config['directory']}/runs/{run_name}"
        submission = "submission.csv" if cluster == "boya" else "submission_hpc.csv"
        actual = dict(csv.reader(io.StringIO(remote(ssh, f"cat {shlex.quote(directory + '/' + submission)}").decode())))
        if actual["train"] != str(config["training_array"]) or (cluster == "wm2" and actual["select"] != str(config["select_job"])):
            raise ValueError(f"{cluster} 实际提交记录已变，先核对 launch.json")
        replacements = config.get("training_replacements", {})
        for key, replacement in replacements.items():
            suffix = key.replace("/", "_")
            if (actual.get("train_" + suffix) != replacement["job_id"]
                    or actual.get("path_" + suffix) != replacement["path"]):
                raise ValueError(f"{cluster} {key} 恢复作业记录不一致")
        ids = ",".join([str(config["training_array"]), *[r["job_id"] for r in replacements.values()]]
                       + ([str(config["select_job"])] if cluster == "wm2" else []))
        command = ("module load slurm; " if cluster == "boya" else "")
        command += f"sacct -X -nP -j {shlex.quote(ids)} --format=JobID%40,State%30,ExitCode"
        accounting = parse_accounting(remote(ssh, command).decode())
        for variant in cluster_variants:
            if variant not in variants:
                continue
            for seed in range(3):
                job = f"{config['training_array']}_{'ABCD'.index(variant) * 3 + seed}"
                job = replacements.get(f"{variant}/seed{seed}", {}).get("job_id", job)
                jobs[f"{variant}/seed{seed}"] = accounting.get(job, {"job_id": job, "state": "UNKNOWN", "exit_code": ""})
        if cluster == "wm2":
            job = str(config["select_job"])
            jobs["bifocal_select"] = accounting.get(job, {"job_id": job, "state": "UNKNOWN", "exit_code": ""})
    return {"training_root": f"{launch['boya']['directory']}/runs/{run_name}",
            "variants": list(variants),
            "checked_at": datetime.now(timezone.utc).isoformat(), "jobs": jobs,
            "ready": all((r["state"], r["exit_code"]) == ("COMPLETED", "0:0") for r in jobs.values()),
            "native_verification": "Selected train wrappers run verify_run after train and exit nonzero on failure."}


def unpack(archive):
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as handle:
        return {member.name: handle.extractfile(member).read() for member in handle if member.isfile()}


def install_files(directory, files):
    """不覆盖已有的不同工件；上传后逐文件读回比较内容，不依赖摘要。"""
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as handle:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            handle.addfile(info, io.BytesIO(data))
    script = """import io,pathlib,sys,tarfile
root=pathlib.Path(sys.argv[1])
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read()),mode='r:gz') as archive:
 for member in archive:
  data=archive.extractfile(member).read(); path=root/member.name
  path.parent.mkdir(parents=True,exist_ok=True)
  if path.exists():
   if path.read_bytes()!=data: raise ValueError('Refusing to overwrite different artifact: '+str(path))
  else: path.write_bytes(data)
"""
    remote(BOYA, f"python3 -c {shlex.quote(script)} {shlex.quote(directory)}", stream.getvalue(), timeout=180)
    fetched = remote(BOYA, f"tar -C {shlex.quote(directory)} -czf - {shlex.join(files)}", timeout=180)
    if unpack(fetched) != files:
        raise ValueError("跨集群工件上传后读回内容不一致")


def launch_generalization(launch, run_name, proof, data_socket):
    if not proof["ready"]:
        raise RuntimeError("所选策略的训练、原生重载和 Bifocal 选参尚未全部成功")
    variants = "".join(proof.get("variants", "ABCD"))
    suffix = "" if variants == "ABCD" else "_" + variants
    # 只有完成门禁放行后才访问 data 节点和复制模型。
    names = {}
    for variant in "CD":
        if variant not in variants:
            continue
        for seed in range(3):
            key = f"{variant}/seed{seed}"
            path = launch["wm2"].get("training_replacements", {}).get(key, {}).get("path", key)
            extra = ("recovery.json", "continuation.json") if path != key else ()
            names.update({f"{path}/{name}": f"{key}/{name}" for name in FILES + extra})
    names.update({name: name for name in ("bifocal/selected.json", "bifocal/best_shared_params.json", "submission_hpc.csv")})
    source = f"{launch['wm2']['directory']}/runs/{run_name}"
    packed = remote(wm2("data", data_socket), f"tar -C {shlex.quote(source)} -czf - {shlex.join(names)}", timeout=180)
    files = unpack(packed)
    if set(files) != set(names):
        raise ValueError("wm2 训练工件不完整")
    files = {names[name]: data for name, data in files.items()}
    files["launch.json"] = (ROOT / "runs" / run_name / "launch.json").read_bytes()
    install_files(proof["training_root"], files)
    # 重复巡检保留第一次放行记录；不因 checked_at 改变而覆盖完成证据。
    command = "import pathlib,sys; p=pathlib.Path(sys.argv[1]); data=sys.stdin.buffer.read(); p.exists() or p.write_bytes(data)"
    remote(BOYA, f"python3 -c {shlex.quote(command)} {shlex.quote(proof['training_root'] + '/training_completion' + suffix + '.json')}",
           (json.dumps(proof, indent=2) + "\n").encode())
    directory = launch["boya"]["directory"]
    out = f"runs/{run_name}_arrival_generalization{suffix}"
    jobs = remote(BOYA, f"module load slurm; cd {shlex.quote(directory)} && bash slurm/submit_arrival_generalization_boya.sh "
                  f"{shlex.quote('runs/' + run_name)} {shlex.quote(out)} {shlex.quote(variants)}").decode()
    return {"out": f"{directory}/{out}", "jobs": dict(csv.reader(io.StringIO(jobs)))}


def existing_generalization(launch, run_name, variants="ABCD"):
    directory = f"{launch['boya']['directory']}/runs/{run_name}"
    suffix = "" if variants == "ABCD" else "_" + variants
    path = shlex.quote(directory + "/arrival_generalization" + suffix + "_jobs.csv")
    records = remote(BOYA, f"if test -f {path}; then cat {path}; fi").decode()
    jobs = dict(csv.reader(io.StringIO(records)))
    if len(jobs) != 6:
        return None
    states = remote(BOYA, "module load slurm; sacct -X -nP -j " + shlex.quote(",".join(jobs.values())) +
                    " --format=JobID%40,State%30,ExitCode").decode()
    return {"already_submitted": True, "out": directory + "_arrival_generalization" + suffix, "jobs": jobs,
            "accounting": parse_accounting(states)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name")
    parser.add_argument("--login-socket", type=Path, required=True)
    parser.add_argument("--data-socket", type=Path)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--variants", choices=("ABCD", "AB"), default="ABCD")
    args = parser.parse_args()
    spec = json.loads((ROOT / "runs" / args.run_name / "launch.json").read_text())
    if args.launch:
        submitted = existing_generalization(spec, args.run_name, args.variants)
        if submitted is not None:
            print(json.dumps(submitted, indent=2))
            return
    proof = check(spec, args.run_name, args.login_socket, args.variants)
    print(json.dumps(proof, indent=2), flush=True)
    if args.launch and proof["ready"]:
        if args.data_socket is None:
            parser.error("所选策略训练已完成；请先认证 wm2 data，再提供 --data-socket")
        print(json.dumps(launch_generalization(spec, args.run_name, proof, args.data_socket), indent=2))


if __name__ == "__main__":
    main()

"""协调器只读门禁与 Slurm 依赖；测试使用人工作业记录，不接触集群。"""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("coordinator", ROOT / "slurm/post_training_generalization.py")
coordinator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coordinator)


@pytest.mark.parametrize("state,exit_code,ready", [("RUNNING", "0:0", False), ("COMPLETED", "1:0", False),
                                                  ("COMPLETED", "0:0", True)])
def test_all_twelve_original_jobs_must_complete_native_reload(monkeypatch, state, exit_code, ready):
    seen = []
    def remote(ssh, command):
        seen.append(command)
        boya = "user@boya.example.invalid" in ssh
        if command.startswith("cat "):
            return b"train,100\n" if boya else b"train,200\nselect,300\n"
        rows = [f"{100 if boya else 200}_{i}|COMPLETED|0:0" for i in (range(6) if boya else range(6, 12))]
        if not boya:
            rows[-1] = f"200_11|{state}|{exit_code}"
            rows.append("300|COMPLETED|0:0")
        return ("\n".join(rows) + "\n").encode()
    monkeypatch.setattr(coordinator, "remote", remote)
    launch = {"boya": {"directory": "/boya", "training_array": 100},
              "wm2": {"directory": "/wm2", "training_array": 200, "select_job": 300}}
    proof = coordinator.check(launch, "run", Path("/tmp/socket"))
    assert proof["ready"] is ready and len(proof["jobs"]) == 13
    assert all("sbatch" not in cmd and "tar " not in cmd for cmd in seen)
    if not ready:
        with pytest.raises(RuntimeError):
            coordinator.launch_generalization(launch, "run", proof, Path("/tmp/data"))
        assert len(seen) == 4


def test_transfer_compares_bytes_and_refuses_changed_artifact(tmp_path, monkeypatch):
    def remote(ssh, command, data=None, timeout=60):
        # 本地 macOS tar 不带 AppleDouble；与实际 Linux 传输节点的归档行为保持一致。
        return subprocess.run(["bash", "-c", command], input=data, capture_output=True, check=True,
                              env={**os.environ, "COPYFILE_DISABLE": "1"}).stdout
    monkeypatch.setattr(coordinator, "remote", remote)
    files = {"C/seed0/model.zip": b"model", "bifocal/selected.json": b"{}"}
    coordinator.install_files(str(tmp_path), files)
    coordinator.install_files(str(tmp_path), files)
    assert (tmp_path / "C/seed0/model.zip").read_bytes() == b"model"
    with pytest.raises(subprocess.CalledProcessError):
        coordinator.install_files(str(tmp_path), {"C/seed0/model.zip": b"changed"})
    assert (tmp_path / "C/seed0/model.zip").read_bytes() == b"model"


@pytest.mark.parametrize("variants,last_index", [("ABCD", 6), ("AB", 4)])
def test_slurm_pipeline_dependencies_and_duplicate_submission(tmp_path, variants, last_index):
    (tmp_path / "slurm").mkdir()
    script = tmp_path / "slurm/submit_arrival_generalization_boya.sh"
    shutil.copy2(ROOT / "slurm" / script.name, script)
    root = tmp_path / "runs/train"
    root.mkdir(parents=True)
    suffix = "" if variants == "ABCD" else "_AB"
    (root / f"training_completion{suffix}.json").write_text("{}")
    (tmp_path / "data").mkdir()
    for name in ("AzureLLMInferenceTrace_code_1week.csv", "BurstGPT_without_fails_1.csv"):
        (tmp_path / "data" / name).write_text("fixture")
    binaries = tmp_path / "bin"
    binaries.mkdir()
    sbatch = binaries / "sbatch"
    sbatch.write_text('#!/bin/bash\nset -eu\necho "$*" >> "$CALLS"\nwc -l < "$CALLS" | tr -d " "\n')
    sbatch.chmod(0o755)
    calls = tmp_path / "calls"
    env = {**os.environ, "PATH": str(binaries) + os.pathsep + os.environ["PATH"], "CALLS": str(calls)}
    command = ["bash", str(script), str(root), str(tmp_path / "new_out"), variants]
    subprocess.run(command, check=True, env=env, capture_output=True)
    subprocess.run(command, check=True, env=env, capture_output=True)
    lines = calls.read_text().splitlines()
    assert len(lines) == 6
    assert "--dependency" not in lines[0]
    assert all(f"--dependency=afterok:{i}" in lines[i] for i in range(1, 6))
    assert f"--array=0-{last_index}%2" in lines[4]
    assert (root / f"arrival_generalization{suffix}_jobs.csv").is_file()
    if variants == "AB":
        assert not (root / "arrival_generalization_jobs.csv").exists()
    assert all("--exclude=node003,hgx002" in line for line in lines)
    assert not (tmp_path / "new_out").exists()


def test_submitted_generalization_monitor_no_longer_requires_wm2(monkeypatch):
    calls = []
    def remote(ssh, command):
        assert ssh == coordinator.BOYA
        calls.append(command)
        if command.startswith("if test"):
            return b"prepare,1\ncalibrate,2\nbuild,3\nall_npu,4\nprofile,5\nreport,6\n"
        return b"1|COMPLETED|0:0\n2|RUNNING|0:0\n"
    monkeypatch.setattr(coordinator, "remote", remote)
    result = coordinator.existing_generalization({"boya": {"directory": "/boya"}}, "run")
    assert result["already_submitted"]
    assert result["accounting"]["2"]["state"] == "RUNNING"
    assert len(calls) == 2


def test_replacement_job_is_required_and_recovery_artifacts_are_mapped(tmp_path, monkeypatch):
    launch = {"boya": {"directory": "/boya", "training_array": 100},
              "wm2": {"directory": "/wm2", "training_array": 200, "select_job": 300,
                      "training_replacements": {"C/seed0": {"job_id": "400_6", "path": "C/seed0_recovered"}}}}
    state = "RUNNING"
    def remote(ssh, command, data=None, timeout=60):
        boya = "user@boya.example.invalid" in ssh
        if command.startswith("cat "):
            return (b"train,100\n" if boya else
                    b"train,200\nselect,300\ntrain_C_seed0,400_6\npath_C_seed0,C/seed0_recovered\n")
        if "sacct" in command:
            rows = [f"{100 if boya else 200}_{i}|COMPLETED|0:0" for i in (range(6) if boya else range(6, 12))]
            if not boya:
                assert "400_6" in command
                rows += ["200_6|FAILED|1:0", f"400_6|{state}|0:0", "300|COMPLETED|0:0"]
            return ("\n".join(rows) + "\n").encode()
        if command.startswith("tar "):
            assert "C/seed0_recovered/last_model.zip" in command
            assert "C/seed0/last_model.zip" not in command
            import io
            import tarfile
            stream = io.BytesIO()
            names = {f"{'C/seed0_recovered' if (v, s) == ('C', 0) else f'{v}/seed{s}'}/{name}": b"artifact"
                     for v in "CD" for s in range(3) for name in coordinator.FILES}
            names.update({"C/seed0_recovered/recovery.json": b"recovery",
                          "C/seed0_recovered/continuation.json": b"continuation",
                          "bifocal/selected.json": b"selected", "bifocal/best_shared_params.json": b"params",
                          "submission_hpc.csv": b"records"})
            with tarfile.open(fileobj=stream, mode="w:gz") as archive:
                for name, value in names.items():
                    info = tarfile.TarInfo(name)
                    info.size = len(value)
                    archive.addfile(info, io.BytesIO(value))
            return stream.getvalue()
        return b"prepare,500\n"
    monkeypatch.setattr(coordinator, "remote", remote)
    proof = coordinator.check(launch, "run", Path("/tmp/socket"))
    assert not proof["ready"] and proof["jobs"]["C/seed0"]["job_id"] == "400_6"
    state = "COMPLETED"
    proof = coordinator.check(launch, "run", Path("/tmp/socket"))
    assert proof["ready"]
    monkeypatch.setattr(coordinator, "ROOT", tmp_path)
    (tmp_path / "runs/run").mkdir(parents=True)
    (tmp_path / "runs/run/launch.json").write_text("{}")
    installed = {}
    monkeypatch.setattr(coordinator, "install_files", lambda directory, files: installed.update(files))
    coordinator.launch_generalization(launch, "run", proof, Path("/tmp/data"))
    assert installed["C/seed0/last_model.zip"] == b"artifact"
    assert installed["C/seed0/recovery.json"] == b"recovery"
    assert not any("seed0_recovered" in name for name in installed)


def test_ab_release_transfers_only_bifocal_and_keeps_full_pipeline_separate(tmp_path, monkeypatch):
    import io
    import tarfile
    launch = {"boya": {"directory": "/boya", "training_array": 100},
              "wm2": {"directory": "/wm2", "training_array": 200, "select_job": 300}}
    calls = []
    artifacts = {"bifocal/selected.json": b"selected", "bifocal/best_shared_params.json": b"params",
                 "submission_hpc.csv": b"records"}
    def remote(ssh, command, data=None, timeout=60):
        calls.append(command)
        boya = "user@boya.example.invalid" in ssh
        if command.startswith("cat "):
            return b"train,100\n" if boya else b"train,200\nselect,300\n"
        if "sacct" in command:
            return (("\n".join(f"100_{i}|COMPLETED|0:0" for i in range(6)) + "\n").encode()
                    if boya else b"200_6|FAILED|1:0\n200_7|RUNNING|0:0\n300|COMPLETED|0:0\n")
        if command.startswith("tar "):
            assert "C/seed" not in command and "D/seed" not in command
            stream = io.BytesIO()
            with tarfile.open(fileobj=stream, mode="w:gz") as archive:
                for name, value in artifacts.items():
                    info = tarfile.TarInfo(name)
                    info.size = len(value)
                    archive.addfile(info, io.BytesIO(value))
            return stream.getvalue()
        return b"prepare,500\n"
    monkeypatch.setattr(coordinator, "remote", remote)
    proof = coordinator.check(launch, "run", Path("/tmp/socket"), "AB")
    assert proof["ready"] and proof["variants"] == list("AB") and len(proof["jobs"]) == 7
    monkeypatch.setattr(coordinator, "ROOT", tmp_path)
    (tmp_path / "runs/run").mkdir(parents=True)
    (tmp_path / "runs/run/launch.json").write_text("{}")
    installed = {}
    monkeypatch.setattr(coordinator, "install_files", lambda directory, files: installed.update(files))
    result = coordinator.launch_generalization(launch, "run", proof, Path("/tmp/data"))
    assert set(installed) == {*artifacts, "launch.json"}
    assert result["out"].endswith("_arrival_generalization_AB")
    assert "training_completion_AB.json" in calls[-2]
    assert calls[-1].endswith("_arrival_generalization_AB AB")

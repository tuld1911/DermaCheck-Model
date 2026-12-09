"""Đưa các lần train (runs/<run>/) vào MLflow — không cần train lại, không cần PC.

Mỗi run → một MLflow run gồm:
  params   : toàn bộ cấu hình (config_snapshot.json, đã làm phẳng: data.*, model.*, phases.*, loss.*, mixup.*...)
  metrics  : train_loss, lr, val_acc, val_macro_f1 theo từng epoch (step = epoch) + chỉ số test cuối
             + kiểm tra ngoài DDI / PAD-UFES-20 + chỉ số công bằng theo tông da (nếu có reports/results_fitz3/<run>.json)
  artifacts: config_snapshot.json, run_meta.json, test_report.json, train_log.csv, kết quả đánh giá ngoài
  tags     : model, cách lấy mẫu, phiên bản trong sổ đăng ký + SHA-256 checkpoint (trọng số không upload — 111 MB/run)
Sổ đăng ký `models/registry.json` được chép sang MLflow Model Registry (model "dermacheck-classifier"),
bản production có alias "production".

Cần một MLflow server đang chạy (artifact đi qua server → đọc được cả từ container):
    bash scripts/mlflow_server.sh                    # hoặc: docker compose --profile mlops up -d mlflow
    .venv-mlflow/bin/python scripts/log_runs_mlflow.py --tracking-uri http://localhost:5001
Chạy lại an toàn: run đã có (cùng tag dermacheck.run_dir) sẽ được bỏ qua, trừ khi --force.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {
    "fitz3_": ("dermacheck-fitz17kc-3class", "Fitzpatrick17k-C, 3 lớp — 4 backbone × 2 cách lấy mẫu (kết quả chính)"),
}
REGISTERED_MODEL = "dermacheck-classifier"


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            for i, x in enumerate(v, 1):
                out.update(flatten(x, f"{key}.{i}."))
        else:
            out[key] = v
    return out


def experiment_for(run: str) -> tuple[str, str] | None:
    if run.startswith("fitz3"):
        return EXPERIMENTS["fitz3_"]
    return None


def external_metrics(run: str) -> dict[str, float]:
    p = ROOT / f"reports/results_fitz3/{run}.json"
    if not p.exists():
        return {}
    e = json.loads(p.read_text())
    m = {"test_malignant_auroc": e["indomain"]["malignant_auroc"],
         "test_malignant_sensitivity": e["indomain"]["malignant_sensitivity"]}
    for k in ("PQD", "DPM", "EOM", "NAR"):
        v = e["indomain"]["fairness"].get(k)
        if v is not None:
            m[f"fairness_{k}"] = v
    for ds, v in e.get("external", {}).items():
        m[f"{ds}_auroc"] = v["overall"]["auroc"]
        m[f"{ds}_sensitivity"] = v["overall"]["sensitivity"]
        m[f"{ds}_specificity"] = v["overall"].get("specificity")
        for g, t in v.get("by_tone", {}).items():
            if t.get("sensitivity") is not None:
                m[f"{ds}_sensitivity_tone{g}"] = t["sensitivity"]
            if t.get("auroc") is not None:
                m[f"{ds}_auroc_tone{g}"] = t["auroc"]
    return {k: float(v) for k, v in m.items() if v is not None}


def log_run(client: MlflowClient, run_dir: Path, registry: dict, force: bool) -> str | None:
    name = run_dir.name
    exp = experiment_for(name)
    if exp is None or not (run_dir / "train_log.csv").exists():
        return None
    exp_name, exp_desc = exp
    e = client.get_experiment_by_name(exp_name)
    exp_id = e.experiment_id if e else client.create_experiment(exp_name, tags={"mlflow.note.content": exp_desc})

    existing = client.search_runs([exp_id], f"tags.`dermacheck.run_dir` = '{name}'")
    if existing and not force:
        print(f"  bỏ qua {name} (đã có trong MLflow)")
        return existing[0].info.run_id
    for r in existing:
        client.delete_run(r.info.run_id)

    cfg = json.loads((run_dir / "config_snapshot.json").read_text())
    meta = json.loads((run_dir / "run_meta.json").read_text()) if (run_dir / "run_meta.json").exists() else {}
    log = pd.read_csv(run_dir / "train_log.csv")
    entry = next((m for m in registry.get("models", []) if m["run"] == name), None)

    tags = {
        "mlflow.runName": name,
        "dermacheck.run_dir": name,
        "model": cfg["model"]["name"],
        "sampling": cfg["data"].get("sampler", "balanced"),
        "selected_by": cfg["train"].get("select_metric", "macro_f1"),
        "source": "imported from runs/ by scripts/log_runs_mlflow.py",
        "mlflow.note.content": f"Run gốc: runs/{name}/ · môi trường: {json.dumps(meta.get('env', {}), ensure_ascii=False)}",
    }
    if entry:
        tags.update({"registry.version": entry["version"], "registry.stage": entry["stage"],
                     "checkpoint.sha256": entry["sha256"]})
    run = client.create_run(exp_id, tags=tags)
    rid = run.info.run_id

    params = [Param(k, str(v)[:6000]) for k, v in flatten(cfg).items()]
    params.append(Param("data.n_train_batches_per_epoch", str(7975 // cfg["train"]["batch_size"])) if name.startswith("fitz3") else Param("dataset", "pacificrm-15class"))
    for i in range(0, len(params), 100):
        client.log_batch(rid, params=params[i:i + 100])

    ts = int(time.time() * 1000)
    metrics = []
    for _, row in log.iterrows():
        step = int(row["epoch"])
        for col in ("train_loss", "lr", "val_acc", "val_macro_f1", "val_weighted_f1", "phase"):
            if col in row and pd.notna(row[col]):
                metrics.append(Metric(col, float(row[col]), ts, step))
    sel = "val_acc" if cfg["train"].get("select_metric") == "accuracy" else "val_macro_f1"
    best = log.loc[log[sel].idxmax()]
    final = {"best_epoch": float(best["epoch"]), "epochs_run": float(log["epoch"].max()),
             "best_val_acc": float(best["val_acc"]), "best_val_macro_f1": float(best["val_macro_f1"]),
             "train_minutes": float(log["elapsed_min"].iloc[-1])}
    rep = run_dir / "test_report.json"
    if rep.exists():
        r = json.loads(rep.read_text())
        final.update({f"test_{k}": float(r[k]) for k in ("accuracy", "macro_f1", "weighted_f1") if k in r})
    final.update(external_metrics(name))
    metrics += [Metric(k, v, ts, 0) for k, v in final.items()]
    for i in range(0, len(metrics), 900):
        client.log_batch(rid, metrics=metrics[i:i + 900])

    for f in ("config_snapshot.json", "run_meta.json", "test_report.json", "train_log.csv"):
        if (run_dir / f).exists():
            client.log_artifact(rid, str(run_dir / f), "run")
    ev = ROOT / f"reports/results_fitz3/{name}.json"
    if ev.exists():
        client.log_artifact(rid, str(ev), "evaluation")
    if entry:
        card = ROOT / "mlops/.tmp" / f"{entry['version']}.json"
        card.parent.mkdir(parents=True, exist_ok=True)
        card.write_text(json.dumps(entry, indent=2, ensure_ascii=False))
        client.log_artifact(rid, str(card), "model_card")
    client.set_terminated(rid, "FINISHED")
    print(f"  {name} → {exp_name} ({len(metrics)} điểm số liệu)")
    return rid


def mirror_registry(client: MlflowClient, registry: dict, run_ids: dict[str, str]) -> None:
    try:
        client.get_registered_model(REGISTERED_MODEL)
    except mlflow.exceptions.MlflowException:
        client.create_registered_model(REGISTERED_MODEL, description=(
            "Phân loại ảnh lâm sàng tổn thương da: ác tính / lành tính / không phải khối u. "
            "Nguồn sự thật để phục vụ là models/registry.json; đây là bản sao để tra cứu."))
    known = {mv.tags.get("registry.version") for mv in client.search_model_versions(f"name = '{REGISTERED_MODEL}'")}
    for m in registry.get("models", []):
        if m["version"] in known or m["run"] not in run_ids:
            continue
        mv = client.create_model_version(
            REGISTERED_MODEL, source=f"runs:/{run_ids[m['run']]}/model_card", run_id=run_ids[m["run"]],
            tags={"registry.version": m["version"], "stage": m["stage"], "checkpoint.sha256": m["sha256"],
                  "checkpoint.path": m["checkpoint"]},
            description=m.get("notes", ""))
        print(f"  Model Registry: {REGISTERED_MODEL} v{mv.version} ← {m['version']} ({m['stage']})")
    for mv in client.search_model_versions(f"name = '{REGISTERED_MODEL}'"):
        if mv.tags.get("registry.version") == registry.get("production"):
            client.set_registered_model_alias(REGISTERED_MODEL, "production", mv.version)
            print(f"  alias production → v{mv.version} ({registry['production']})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracking-uri", default="http://localhost:5001")
    ap.add_argument("--force", action="store_true", help="ghi đè run đã có")
    a = ap.parse_args()
    mlflow.set_tracking_uri(a.tracking_uri)
    client = MlflowClient()
    registry = json.loads((ROOT / "models/registry.json").read_text())
    run_ids = {}
    for d in sorted((ROOT / "runs").iterdir()):
        if d.is_dir():
            rid = log_run(client, d, registry, a.force)
            if rid:
                run_ids[d.name] = rid
    mirror_registry(client, registry, run_ids)
    print(f"Xong: {len(run_ids)} run. Mở {a.tracking_uri}")


if __name__ == "__main__":
    main()

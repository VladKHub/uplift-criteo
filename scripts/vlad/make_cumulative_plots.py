import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "common"))
from metrics import qini_curve

FIG_DIR = REPO_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_from_npz(npz_path: Path, metrics_csv: Path, split: str, title: str, out_path: Path, exclude_prefixes=()):
    data = np.load(npz_path)
    mdf = pd.read_csv(metrics_csv)
    mdf = mdf[mdf["split"] == split].drop_duplicates(subset=["model"], keep="first")

    fig, ax = plt.subplots(figsize=(8.5, 5))
    last_cum = None

    for _, row in mdf.iterrows():
        name = row["model"]
        if any(name.startswith(p) for p in exclude_prefixes):
            continue
        fr_key = f"{name}__{split}__frac"
        q_key = f"{name}__{split}__qini"
        if fr_key not in data:
            continue

        fr = data[fr_key]
        q_cum = data[q_key] * fr  # перевод в кумулятивный прирост
        last_cum = q_cum[-1]
        ax.plot(fr * 100, q_cum * 100, label=f"{name} (qini={row['qini_auc']:.5f})", lw=1.8)

    if last_cum is not None:
        ax.plot([0, 100], [0, last_cum * 100], color="gray", ls="--", lw=1.2, label="Random targeting")

    ax.set_xlabel("Доля отобранных пользователей (%)")
    ax.set_ylabel("Накопленный прирост визитов (п.п. от всей выборки)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Сохранено: {out_path}")


# 1. График Трека C (Влад) — из curves.npz (автоматически убирает дубли в легенде!)
plot_from_npz(
    npz_path=REPO_ROOT / "outputs" / "vlad" / "curves.npz",
    metrics_csv=REPO_ROOT / "outputs" / "vlad" / "metrics.csv",
    split="val",
    title="Трек C: Кумулятивные Qini-кривые (Validation)",
    out_path=FIG_DIR / "track_c_qini_val.png",
)

# 2. График Трека A (Андрей) — из outputs/two_model/curves.npz (если файл есть)
npz_a = REPO_ROOT / "outputs" / "two_model" / "curves.npz"
if npz_a.exists():
    plot_from_npz(
        npz_path=npz_a,
        metrics_csv=REPO_ROOT / "outputs" / "two_model" / "metrics.csv",
        split="test",
        title="Трек A: Кумулятивные Qini-кривые (Test)",
        out_path=FIG_DIR / "track_a_qini_test.png",
    )
else:
    # Запасной вариант по сохраненным test.parquet Андрея
    df_lr = pd.read_parquet(REPO_ROOT / "outputs" / "two_model" / "pred_two_model_logreg_test.parquet")
    df_base = pd.read_parquet(REPO_ROOT / "outputs" / "two_model" / "pred_response_logreg_test.parquet")
    test_idx = np.load(REPO_ROOT / "data" / "splits" / "test_idx.npy")
    raw = pd.read_parquet(REPO_ROOT / "data" / "processed" / "criteo_processed.parquet", columns=["treatment", "visit"]).iloc[test_idx]
    y_te, t_te = raw["visit"].to_numpy(), raw["treatment"].to_numpy()

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for label, u, q_val in [
        ("two_model_logreg", df_lr["uplift"].to_numpy(), 0.03042),
        ("response_logreg", df_base["uplift"].to_numpy(), 0.02534),
    ]:
        fr, q = qini_curve(y_te, u, t_te)
        ix = np.unique(np.linspace(0, len(fr) - 1, 1000).astype(int))
        fr_d, q_cum = fr[ix], q[ix] * fr[ix]
        ax.plot(fr_d * 100, q_cum * 100, label=f"{label} (qini={q_val:.5f})", lw=1.8)

    ax.plot([0, 100], [0, q_cum[-1] * 100], color="gray", ls="--", lw=1.2, label="Random targeting")
    ax.set_xlabel("Доля отобранных пользователей (%)")
    ax.set_ylabel("Накопленный прирост визитов (п.п. от всей выборки)")
    ax.set_title("Трек A: Кумулятивные Qini-кривые (Test)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "track_a_qini_test.png", dpi=150)
    plt.close(fig)
    print(f"Сохранено: {FIG_DIR / 'track_a_qini_test.png'}")

# 3. График Трека B (Егор) — из notebooks/egor/b7_val_predictions.parquet
pred_b_path = REPO_ROOT / "notebooks" / "egor" / "b7_val_predictions.parquet"
metrics_b_path = REPO_ROOT / "notebooks" / "egor" / "b7_metrics.csv"
if pred_b_path.exists():
    df_b = pd.read_parquet(pred_b_path)
    y_va, t_va = df_b["visit"].to_numpy(), df_b["treatment"].to_numpy()
    qini_map = {}
    if metrics_b_path.exists():
        mb = pd.read_csv(metrics_b_path)
        qini_map = dict(zip(mb["model"], mb["Qini"]))

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for col in [c for c in df_b.columns if c.startswith("tau_")]:
        name = col.replace("tau_", "")
        fr, q = qini_curve(y_va, df_b[col].to_numpy(), t_va)
        ix = np.unique(np.linspace(0, len(fr) - 1, 1000).astype(int))
        fr_d, q_cum = fr[ix], q[ix] * fr[ix]
        lbl = f"{name} (qini={qini_map[name]:.5f})" if name in qini_map else name
        ax.plot(fr_d * 100, q_cum * 100, label=lbl, lw=1.8)

    ax.plot([0, 100], [0, q_cum[-1] * 100], color="gray", ls="--", lw=1.2, label="Random targeting")
    ax.set_xlabel("Доля отобранных пользователей (%)")
    ax.set_ylabel("Накопленный прирост визитов (п.п. от всей выборки)")
    ax.set_title("Трек B: Кумулятивные Qini-кривые (Validation)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "track_b_qini_val.png", dpi=150)
    plt.close(fig)
    print(f"Сохранено: {FIG_DIR / 'track_b_qini_val.png'}")

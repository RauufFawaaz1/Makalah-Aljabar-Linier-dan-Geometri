import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Rectangle

# --- KONFIGURASI ---
INPUT_CSV = "pl_2015_2016_xt_events.csv"
OUTPUT_DIR = "output"
GRID = (12, 8)  # (nx, ny): 12x8 = 96 zona; ganti ke (4, 3) untuk contoh matriks kecil
TOL = 1e-15


def fmt(arr):
    return np.array2string(
        arr,
        formatter={"float_kind": lambda v: f"{v:.4f}"},
        separator=", ",
        threshold=np.inf,
        max_line_width=np.inf,
    )


def ke_zona(x, y, nx, ny):
    ix = np.clip(np.floor(x * nx / 120.0).astype(int), 0, nx - 1)
    iy = np.clip(np.floor(y * ny / 80.0).astype(int), 0, ny - 1)
    return iy * nx + ix


def bangun_A_b(df, nx, ny):
    n = nx * ny
    zs = ke_zona(df["x_start"].to_numpy(float), df["y_start"].to_numpy(float), nx, ny)
    total = np.bincount(zs, minlength=n).astype(float)
    gol = np.bincount(zs[df["is_goal"].to_numpy(bool)], minlength=n).astype(float)

    x_e, y_e = df["x_end"].to_numpy(float), df["y_end"].to_numpy(float)
    gerak = (
        (df["pass_sukses"].to_numpy(bool) | (df["type"].to_numpy() == "Carry"))
        & np.isfinite(x_e)
        & np.isfinite(y_e)
    )
    ze = ke_zona(x_e[gerak], y_e[gerak], nx, ny)
    T = np.bincount(zs[gerak] * n + ze, minlength=n * n).reshape(n, n).astype(float)

    M, b = np.zeros((n, n)), np.zeros(n)
    ada = total > 0
    M[ada] = T[ada] / total[ada, None]
    b[ada] = gol[ada] / total[ada]  
    return np.eye(n) - M, b


def lu_gauss(A):
    U = A.astype(float, copy=True)
    n = len(U)
    L, perm, p = np.eye(n), np.arange(n), 0
    for k in range(n - 1):
        if abs(U[k, k]) < TOL:
            r = next((i for i in range(k + 1, n) if abs(U[i, k]) >= TOL), None)
            if r is None:
                raise ValueError(f"Matriks singular (pivot nol di kolom {k}).")
            U[[k, r], k:] = U[[r, k], k:]
            L[[k, r], :k] = L[[r, k], :k]
            perm[[k, r]] = perm[[r, k]]
            p += 1
        m = U[k + 1:, k] / U[k, k]
        L[k + 1:, k] = m
        U[k + 1:, k:] -= np.outer(m, U[k, k:])
        U[k + 1:, k] = 0.0
    if abs(U[-1, -1]) < TOL:
        raise ValueError(f"Matriks singular (pivot nol di kolom {n - 1}).")
    return perm, L, U, p


def substitusi_maju(L, b):
    y = np.zeros(len(L))
    for i in range(len(L)):
        y[i] = b[i] - np.dot(L[i, :i], y[:i])
    return y


def substitusi_mundur(U, y):
    x = np.zeros(len(U))
    for i in range(len(U) - 1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i + 1:], x[i + 1:])) / U[i, i]
    return x


def simpan_heatmap(grid_xt, nx, ny, path_png):
    fig, ax = plt.subplots(figsize=(9.2, 6.0))
    vmax = float(np.max(grid_xt))
    im = ax.imshow(
        grid_xt, origin="upper", extent=[0, 120, 80, 0],
        cmap="YlOrRd", vmin=0, vmax=vmax, aspect="equal",
    )

    for patch in [
        Rectangle((0, 0), 120, 80, fill=False, ec="#222", lw=1.1, alpha=0.65),
        Circle((60, 40), 10, fill=False, ec="#222", lw=1.1, alpha=0.65),
        Rectangle((0, 18), 18, 44, fill=False, ec="#222", lw=1.1, alpha=0.65),
        Rectangle((0, 30), 6, 20, fill=False, ec="#222", lw=1.1, alpha=0.65),
        Arc((12, 40), 20, 20, theta1=307, theta2=53, color="#222", lw=1.1, alpha=0.65),
        Rectangle((102, 18), 18, 44, fill=False, ec="#222", lw=1.1, alpha=0.65),
        Rectangle((114, 30), 6, 20, fill=False, ec="#222", lw=1.1, alpha=0.65),
        Arc((108, 40), 20, 20, theta1=127, theta2=233, color="#222", lw=1.1, alpha=0.65),
    ]:
        ax.add_patch(patch)
    ax.plot([60, 60], [0, 80], color="#222", lw=1.1, alpha=0.65)

    dx, dy = 120.0 / nx, 80.0 / ny
    cmap = plt.get_cmap("YlOrRd")
    if nx <= 16 and ny <= 12:
        fs = 6.5 if nx == 12 else (4.8 if nx == 16 else 8.5)
        for iy in range(ny):
            for ix in range(nx):
                val = grid_xt[iy, ix]
                r, g, b_c, _ = cmap(val / vmax if vmax > 0 else 0)
                warna = "#111" if 0.299 * r + 0.587 * g + 0.114 * b_c > 0.55 else "#fff"
                ax.text((ix + 0.5) * dx, (iy + 0.5) * dy, f"{val:.3f}",
                        ha="center", va="center", fontsize=fs, color=warna)

    ax.set_xlim(-2, 122)
    ax.set_ylim(82, -2)
    ax.set_xlabel("Koordinat X (yard) — Arah serangan →")
    ax.set_ylabel("Koordinat Y (yard)")
    ax.set_title(f"Heatmap Expected Threat (xT) — Grid {nx}×{ny}", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.032, pad=0.025, label="Nilai xT")
    fig.tight_layout()
    fig.savefig(path_png, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    nx, ny = GRID

    # 1. Baca CSV dan bangun matriks input A serta vektor b
    df = pd.read_csv(INPUT_CSV).dropna(subset=["x_start", "y_start"])
    df["pass_sukses"] = df["pass_sukses"].fillna(False).astype(bool)
    df["is_goal"] = df["is_goal"].fillna(False).astype(bool)
    if "shot_type" in df.columns:
        df = df[~((df["type"] == "Shot") & (df["shot_type"] == "Penalty"))]

    A, b = bangun_A_b(df, nx, ny)

    # 2. Dekomposisi LU-Gauss, substitusi maju (y), substitusi mundur (x)
    perm, L, U, p = lu_gauss(A)
    y = substitusi_maju(L, b[perm])
    x = substitusi_mundur(U, y)
    grid_xt = x.reshape(ny, nx)

    # 3. Simpan hasil teks (A, b, L, U, y, x) dan gambar heatmap
    path_txt = os.path.join(OUTPUT_DIR, f"hasil_xt_{nx}x{ny}.txt")
    path_png = os.path.join(OUTPUT_DIR, f"heatmap_xt_{nx}x{ny}.png")
    with open(path_txt, "w", encoding="utf-8") as f:
        f.write(f"Grid: {nx}x{ny} ({nx * ny} zona) | Jumlah tukar baris (p): {p}\n")
        f.write(f"\nMatriks A (I - M):\n{fmt(A)}\n")
        f.write(f"\nVektor b:\n{fmt(b)}\n")
        f.write(f"\nMatriks L:\n{fmt(L)}\n")
        f.write(f"\nMatriks U:\n{fmt(U)}\n")
        f.write(f"\nHasil Substitusi Maju (y):\n{fmt(y)}\n")
        f.write(f"\nHasil Substitusi Mundur (x):\n{fmt(x)}\n")
        f.write(f"\nGrid xT ({ny}x{nx}):\n{fmt(grid_xt)}\n")

    simpan_heatmap(grid_xt, nx, ny, path_png)

    # 4. Tampilkan ringkasan di terminal
    print(f"Baris data dipakai : {len(df):,} | Grid: {nx}x{ny} ({nx * ny} zona) | Tukar baris (p): {p}")
    if len(A) <= 16:
        print(f"\nMatriks A:\n{fmt(A)}\n\nVektor b:\n{fmt(b)}")
        print(f"\nMatriks L:\n{fmt(L)}\n\nMatriks U:\n{fmt(U)}\n\nVektor y:\n{fmt(y)}")
    else:
        print(f"\nMatriks A, L, U tidak ditampilkan karena terlalu besar ({len(A)}x{len(A)}). Lengkapnya ada di {path_txt}.")

    print(f"\nGrid xT ({ny}x{nx}):\n{fmt(grid_xt)}")
    print("\n5 Zona xT Tertinggi:")
    for z in np.argsort(x)[::-1][:5]:
        iy, ix = divmod(int(z), nx)
        print(f"  Z{z} (x={ix * 120 / nx:.0f}-{(ix + 1) * 120 / nx:.0f}, y={iy * 80 / ny:.0f}-{(iy + 1) * 80 / ny:.0f}) : {x[z]:.4f}")
    print(f"\nTersimpan: {path_txt} & {path_png}")
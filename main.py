import customtkinter as ctk
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

matplotlib.use("TkAgg")
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ============================================================
#  АЛГОРИТМИ
# ============================================================

def generate_points(n: int):
    BASE_X = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
    BASE_Y = np.array([4.2, 5.1, 5.9, 7.2, 8.5])
    if n == 5:
        return BASE_X.copy(), BASE_Y.copy()
    x_new = np.linspace(BASE_X[0], BASE_X[-1], n)
    y_new = lagrange_interpolate(BASE_X, BASE_Y, x_new)
    return x_new, y_new

def lagrange_interpolate(xs, ys, x_eval):
    n = len(xs)
    result = np.zeros_like(x_eval, dtype=float)
    for i in range(n):
        basis = np.ones_like(x_eval, dtype=float)
        for j in range(n):
            if j != i:
                basis *= (x_eval - xs[j]) / (xs[i] - xs[j])
        result += ys[i] * basis
    return result

def lsm_linear(xs, ys, x_eval):
    n = len(xs)
    sx  = np.sum(xs)
    sy  = np.sum(ys)
    sx2 = np.sum(xs ** 2)
    sxy = np.sum(xs * ys)
    det = n * sx2 - sx ** 2
    b = (sy * sx2 - sx * sxy) / det
    a = (n * sxy - sx * sy) / det
    return a * x_eval + b, a, b

def lsm_quadratic(xs, ys, x_eval):
    A = np.column_stack([np.ones(len(xs)), xs, xs ** 2])
    coeffs = np.linalg.solve(A.T @ A, A.T @ ys)
    A_e = np.column_stack([np.ones(len(x_eval)), x_eval, x_eval ** 2])
    return A_e @ coeffs, coeffs

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

# ============================================================
#  ГОЛОВНИЙ ЗАСТОСУНОК
# ============================================================

class Lab4App(ctk.CTk):
    POINT_SETS = [5, 10, 20]
    C = {
        "lagr":  "#81C784",
        "lsml":  "#FFB74D",
        "lsmq":  "#F06292",
        "nodes": "#FFFFFF",
    }

    def __init__(self):
        super().__init__()
        self.title("ЛР №4 — Апроксимація: Лагранж + МНК")
        self.geometry("1300x840")
        self.resizable(True, True)
        self._n_var = ctk.IntVar(value=5)
        self._build_ui()
        self._run()

    # ──────────────────────────────────────
    def _build_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ── Бічна панель ──────────────────
        side = ctk.CTkFrame(self, width=250, corner_radius=0)
        side.grid(row=0, column=0, sticky="nsew")
        side.grid_propagate(False)

        ctk.CTkLabel(side, text="ЛР №4", font=ctk.CTkFont(size=20, weight="bold")).pack(pady=(20, 2), padx=16, anchor="w")
        ctk.CTkLabel(side, text="Лагранж  +  МНК", font=ctk.CTkFont(size=12), text_color="gray").pack(padx=16, anchor="w")

        self._sep(side)
        ctk.CTkLabel(side, text="Кількість точок:", font=ctk.CTkFont(size=13)).pack(padx=16, anchor="w")
        for n in self.POINT_SETS:
            ctk.CTkRadioButton(side, text=f"{n} точок", variable=self._n_var, value=n, command=self._run).pack(padx=28, pady=3, anchor="w")

        self._sep(side)
        ctk.CTkLabel(side, text="Базові вузли (n=5):", font=ctk.CTkFont(size=13)).pack(padx=16, anchor="w")
        for x, y in [(2, 4.2), (3, 5.1), (4, 5.9), (5, 7.2), (6, 8.5)]:
            ctk.CTkLabel(side, text=f"  ({x:.0f} ,  {y})", font=ctk.CTkFont(family="Courier", size=12)).pack(padx=16, anchor="w")

        self._sep(side)
        ctk.CTkLabel(side, text="RMSE:", font=ctk.CTkFont(size=13)).pack(padx=16, anchor="w")
        self.lbl_r_lagr = ctk.CTkLabel(side, text="Лагранж  : —", font=ctk.CTkFont(family="Courier", size=12))
        self.lbl_r_lagr.pack(padx=16, anchor="w")
        self.lbl_r_lsml = ctk.CTkLabel(side, text="МНК лін  : —", font=ctk.CTkFont(family="Courier", size=12))
        self.lbl_r_lsml.pack(padx=16, anchor="w")
        self.lbl_r_lsmq = ctk.CTkLabel(side, text="МНК кв   : —", font=ctk.CTkFont(family="Courier", size=12))
        self.lbl_r_lsmq.pack(padx=16, anchor="w")

        self._sep(side)
        ctk.CTkLabel(side, text="Формули МНК:", font=ctk.CTkFont(size=13)).pack(padx=16, anchor="w")
        self.lbl_fl = ctk.CTkLabel(side, text="лін: —", font=ctk.CTkFont(family="Courier", size=11), wraplength=220, justify="left")
        self.lbl_fl.pack(padx=16, anchor="w")
        self.lbl_fq = ctk.CTkLabel(side, text="кв: —", font=ctk.CTkFont(family="Courier", size=11), wraplength=220, justify="left")
        self.lbl_fq.pack(padx=16, anchor="w")

        ctk.CTkButton(side, text="⟳  Перерахувати", command=self._run).pack(padx=16, pady=(24, 8), fill="x")

        # ── Права область ─────────────────
        right = ctk.CTkFrame(self, fg_color="transparent", corner_radius=0)
        right.grid(row=0, column=1, sticky="nsew", padx=6, pady=6)
        right.grid_rowconfigure(0, weight=1)
        right.grid_columnconfigure(0, weight=1)

        tabs = ctk.CTkTabview(right, corner_radius=8)
        tabs.grid(row=0, column=0, sticky="nsew")

        t_lagr = tabs.add("Лагранж (3 графіки)")
        t_lsm  = tabs.add("МНК (3 графіки)")
        t_cmp  = tabs.add("Порівняння")
        t_tbl  = tabs.add("Таблиця значень")

        for t in (t_lagr, t_lsm, t_cmp, t_tbl):
            t.grid_rowconfigure(0, weight=1)
            t.grid_columnconfigure(0, weight=1)

        self.fig_lagr, _ = plt.subplots(1, 3, figsize=(12, 4), facecolor="#1a1a2e")
        self.cv_lagr = FigureCanvasTkAgg(self.fig_lagr, t_lagr)
        self.cv_lagr.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        self.fig_lsm, _ = plt.subplots(1, 3, figsize=(12, 4), facecolor="#1a1a2e")
        self.cv_lsm = FigureCanvasTkAgg(self.fig_lsm, t_lsm)
        self.cv_lsm.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        self.fig_cmp, _ = plt.subplots(figsize=(10, 5), facecolor="#1a1a2e")
        self.cv_cmp = FigureCanvasTkAgg(self.fig_cmp, t_cmp)
        self.cv_cmp.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        self.txt_tbl = ctk.CTkTextbox(t_tbl, font=ctk.CTkFont(family="Courier", size=12))
        self.txt_tbl.grid(row=0, column=0, sticky="nsew")

    @staticmethod
    def _sep(parent):
        ctk.CTkLabel(parent, text="─" * 30, text_color="gray").pack(pady=(10, 4))

    # ──────────────────────────────────────
    def _run(self):
        n = self._n_var.get()
        xs, ys = generate_points(n)
        xp = np.linspace(xs[0], xs[-1], 500)

        y_lagr           = lagrange_interpolate(xs, ys, xp)
        y_lsml, al, bl  = lsm_linear(xs, ys, xp)
        y_lsmq, cq      = lsm_quadratic(xs, ys, xp)

        yl_n             = lagrange_interpolate(xs, ys, xs)
        ym_n, _, _       = lsm_linear(xs, ys, xs)
        yq_n, _          = lsm_quadratic(xs, ys, xs)

        self.lbl_r_lagr.configure(text=f"Лагранж  : {rmse(ys,yl_n):.6f}")
        self.lbl_r_lsml.configure(text=f"МНК лін  : {rmse(ys,ym_n):.6f}")
        self.lbl_r_lsmq.configure(text=f"МНК кв   : {rmse(ys,yq_n):.6f}")
        self.lbl_fl.configure(text=f"y = {al:.4f}·x + {bl:.4f}")
        a0,a1,a2 = cq
        self.lbl_fq.configure(text=f"y = {a0:.4f} + {a1:.4f}·x\n  + {a2:.4f}·x²")

        self._draw_lagr(xs, ys, xp, y_lagr, n)
        self._draw_lsm(xs, ys, xp, y_lsml, y_lsmq, al, bl, cq, n)
        self._draw_cmp(xs, ys, xp, y_lagr, y_lsml, y_lsmq, n)
        self._draw_tbl(xs, ys)

    @staticmethod
    def _sax(ax, title, ylabel="y"):
        ax.set_facecolor("#0d0d1a")
        ax.set_title(title, color="white", fontsize=9, pad=5)
        ax.set_xlabel("x", color="#aaa", fontsize=8)
        ax.set_ylabel(ylabel, color="#aaa", fontsize=8)
        ax.tick_params(colors="#aaa", labelsize=7)
        for s in ax.spines.values():
            s.set_edgecolor("#333355")
        ax.grid(True, color="#1e1e3a", lw=0.5)
        ax.legend(fontsize=7, facecolor="#111122", edgecolor="#333355", labelcolor="white")

    @staticmethod
    def _ascale(ax, *arrs, xs=None):
        all_y = np.concatenate([np.asarray(a).ravel() for a in arrs])
        yn, yx = float(np.nanmin(all_y)), float(np.nanmax(all_y))
        py = max((yx - yn) * 0.10, 0.3)
        ax.set_ylim(yn - py, yx + py)
        if xs is not None:
            xn, xx = float(np.nanmin(xs)), float(np.nanmax(xs))
            px = max((xx - xn) * 0.05, 0.05)
            ax.set_xlim(xn - px, xx + px)

    def _draw_lagr(self, xs, ys, xp, yl, n):
        self.fig_lagr.clf()
        axes = self.fig_lagr.subplots(1, 3)
        self.fig_lagr.patch.set_facecolor("#1a1a2e")
        self.fig_lagr.suptitle(f"Інтерполяція Лагранжа  —  {n} точок", color="white", fontsize=11)
        C = self.C

        ax = axes[0]
        ax.plot(xp, yl, color=C["lagr"], lw=2, label="L(x)")
        ax.scatter(xs, ys, color=C["nodes"], s=45, zorder=5, edgecolors=C["lagr"], lw=1, label="Вузли")
        self._ascale(ax, yl, ys, xs=xp)
        self._sax(ax, "Крива Лагранжа")

        ax = axes[1]
        err = np.abs(ys - lagrange_interpolate(xs, ys, xs))
        ax.bar(xs, err, color=C["lagr"], alpha=0.75, width=(xs[-1]-xs[0])/(len(xs)*2), label="|y - L(x)|")
        self._ascale(ax, err, xs=xs)
        self._sax(ax, "Абсолютна похибка", ylabel="|err|")

        ax = axes[2]
        mid = (xp[0] + xp[-1]) / 2
        hw  = (xp[-1] - xp[0]) / 4
        xz  = np.linspace(mid - hw, mid + hw, 300)
        yz  = lagrange_interpolate(xs, ys, xz)
        mk  = (xs >= mid - hw) & (xs <= mid + hw)
        ax.plot(xz, yz, color=C["lagr"], lw=2, label="L(x) zoom")
        if mk.any():
            ax.scatter(xs[mk], ys[mk], color=C["nodes"], s=50, zorder=5, edgecolors=C["lagr"], lw=1, label="Вузли")
        self._ascale(ax, yz, ys[mk] if mk.any() else ys, xs=xz)
        self._sax(ax, "Збільшений фрагмент")

        self.fig_lagr.tight_layout(rect=[0, 0, 1, 0.92])
        self.cv_lagr.draw()

    def _draw_lsm(self, xs, ys, xp, yl, yq, al, bl, cq, n):
        self.fig_lsm.clf()
        axes = self.fig_lsm.subplots(1, 3)
        self.fig_lsm.patch.set_facecolor("#1a1a2e")
        self.fig_lsm.suptitle(f"МНК — {n} точок", color="white", fontsize=11)
        C = self.C

        ax = axes[0]
        ax.plot(xp, yl, color=C["lsml"], lw=2, label=f"y={al:.3f}x+{bl:.3f}")
        ax.scatter(xs, ys, color=C["nodes"], s=45, zorder=5, edgecolors=C["lsml"], lw=1, label="Дані")
        self._ascale(ax, yl, ys, xs=xp)
        self._sax(ax, "МНК лінійний")

        ax = axes[1]
        a0,a1,a2 = cq
        ax.plot(xp, yq, color=C["lsmq"], lw=2, label=f"y={a0:.2f}+{a1:.2f}x+{a2:.2f}x²")
        ax.scatter(xs, ys, color=C["nodes"], s=45, zorder=5, edgecolors=C["lsmq"], lw=1, label="Дані")
        self._ascale(ax, yq, ys, xs=xp)
        self._sax(ax, "МНК квадратичний")

        ax = axes[2]
        ym_n, _, _ = lsm_linear(xs, ys, xs)
        yq_n, _    = lsm_quadratic(xs, ys, xs)
        rl = ys - ym_n
        rq = ys - yq_n
        ax.plot(xs, rl, "o--", color=C["lsml"], lw=1.5, ms=5, label="Залишок лін.")
        ax.plot(xs, rq, "s--", color=C["lsmq"], lw=1.5, ms=5, label="Залишок кв.")
        ax.axhline(0, color="white", lw=0.7, ls=":")
        self._ascale(ax, rl, rq, xs=xs)
        self._sax(ax, "Залишки", ylabel="y − ŷ")

        self.fig_lsm.tight_layout(rect=[0, 0, 1, 0.92])
        self.cv_lsm.draw()

    def _draw_cmp(self, xs, ys, xp, yl, ym, yq, n):
        self.fig_cmp.clf()
        ax = self.fig_cmp.add_subplot(111, facecolor="#0d0d1a")
        self.fig_cmp.patch.set_facecolor("#1a1a2e")
        C = self.C
        ax.scatter(xs, ys, color=C["nodes"], s=55, zorder=6, edgecolors="white", lw=0.8, label="Вихідні дані")
        ax.plot(xp, yl, color=C["lagr"],  lw=2,   label="Лагранж L(x)")
        ax.plot(xp, ym, "--", color=C["lsml"], lw=1.8, label="МНК лінійний")
        ax.plot(xp, yq, "-.", color=C["lsmq"], lw=1.8, label="МНК квадратичний")
        self._ascale(ax, yl, ym, yq, ys, xs=xp)
        self._sax(ax, f"Порівняння методів — {n} точок")
        self.fig_cmp.tight_layout()
        self.cv_cmp.draw()

    def _draw_tbl(self, xs, ys):
        yl = lagrange_interpolate(xs, ys, xs)
        ym, _, _ = lsm_linear(xs, ys, xs)
        yq, _    = lsm_quadratic(xs, ys, xs)

        hdr = (f"  {'x':>7}  {'y факт':>9}  {'Лагранж':>10}"
               f"  {'МНК лін':>10}  {'МНК кв':>10}"
               f"  {'|e Lagr|':>10}  {'|e МНК лін|':>12}\n")
        sep = "  " + "─" * 76 + "\n"
        rows = [hdr, sep]
        for i in range(len(xs)):
            rows.append(f"  {xs[i]:>7.3f}  {ys[i]:>9.4f}  {yl[i]:>10.4f}  {ym[i]:>10.4f}  {yq[i]:>10.4f}  {abs(ys[i]-yl[i]):>10.6f}  {abs(ys[i]-ym[i]):>12.6f}\n")
        rows.append(sep)
        rows.append(f"\n  RMSE Лагранж : {rmse(ys,yl):.8f}\n")
        rows.append(f"  RMSE МНК лін : {rmse(ys,ym):.8f}\n")
        rows.append(f"  RMSE МНК кв  : {rmse(ys,yq):.8f}\n")

        self.txt_tbl.configure(state="normal")
        self.txt_tbl.delete("1.0", "end")
        self.txt_tbl.insert("end", "".join(rows))
        self.txt_tbl.configure(state="disabled")

# ============================================================
if __name__ == "__main__":
    app = Lab4App()
    app.mainloop()
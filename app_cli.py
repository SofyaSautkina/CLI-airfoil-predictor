import argparse
import joblib
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="Прогноз аэродинамических характеристик профиля (Cy, Cx, K)"
    )
    parser.add_argument("--alpha-min", type=float, default=0.0, help="Начальный угол атаки, град")
    parser.add_argument("--alpha-max", type=float, default=18.0, help="Конечный угол атаки, град")
    parser.add_argument("--step", type=float, default=0.05, help="Шаг сетки по углу атаки, град")
    parser.add_argument("--thickness", type=float, default=0.12, help="Относительная толщина t")
    parser.add_argument("--k-ratio", type=float, default=0.95, help="Доля от K_max для коридора")
    parser.add_argument("--no-log-cx", action="store_true", help="Если Cx предсказывается напрямую")
    parser.add_argument("--model-cy", default="model_cy.joblib", help="Путь к модели Cy")
    parser.add_argument("--model-cx", default="model_log_cx.joblib", help="Путь к модели Cx")
    parser.add_argument("--plot", action="store_true", help="Показать график")
    parser.add_argument("--save-plot", default=None, help="Сохранить график в файл (например, k_curve.png)")
    args = parser.parse_args()

    alphas = np.arange(args.alpha_min, args.alpha_max + args.step / 2, args.step)
    X_grid = np.column_stack([alphas, np.full_like(alphas, args.thickness)])

    cy_p = joblib.load(args.model_cy).predict(X_grid)
    raw_cx = joblib.load(args.model_cx).predict(X_grid)
    cx_p = raw_cx if args.no_log_cx else np.power(10.0, raw_cx)
    k_p = cy_p / cx_p

    idx_star = int(np.argmax(k_p))
    alpha_star = float(alphas[idx_star])
    k_max = float(k_p[idx_star])

    k_thresh = args.k_ratio * k_max
    in_band = k_p >= k_thresh
    band_idx = np.where(in_band)[0]
    alpha_low = float(alphas[band_idx[0]])
    alpha_high = float(alphas[band_idx[-1]])

    print(
        f"Профиль: t = {args.thickness:.3f} | "
        f"сетка α: [{args.alpha_min}; {args.alpha_max}] (шаг {args.step})"
    )
    print(f"Cy(α_min) = {cy_p[0]:.4f} | Cx(α_min) = {cx_p[0]:.5f} | K(α_min) = {k_p[0]:.2f}")
    print(
        f"α* = {alpha_star:.2f}° | K_max = {k_max:.2f} "
        f"(Cy = {cy_p[idx_star]:.4f}, Cx = {cx_p[idx_star]:.5f})"
    )
    print(
        f"Коридор K >= {args.k_ratio * 100:.0f}% K_max: "
        f"[{alpha_low:.2f}°; {alpha_high:.2f}°]"
    )

    if args.plot or args.save_plot:
        plt.figure(figsize=(8.0, 4.5))
        plt.plot(alphas, k_p, color="#0B4F6C", linewidth=2.2, label="Прогноз K(α)")
        plt.axhline(k_thresh, color="#C85A32", linestyle="--", label=f"{args.k_ratio * 100:.0f}% K_max")
        plt.fill_between(alphas, 0, k_p, where=in_band, color="#0B4F6C", alpha=0.14)
        plt.scatter([alpha_star], [k_max], color="#1F2421", s=45, zorder=5)
        plt.title(f"t = {args.thickness:.3f}, α* = {alpha_star:.2f}°")
        plt.xlabel("α, град")
        plt.ylabel("K = Cy / Cx")
        plt.ylim(bottom=0)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.legend()
        plt.tight_layout()
        if args.save_plot:
            plt.savefig(args.save_plot, dpi=200)
        if args.plot:
            plt.show()


if __name__ == "__main__":
    main()
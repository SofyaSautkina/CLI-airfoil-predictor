from __future__ import annotations

import argparse
from pathlib import Path
import sys
import joblib
import matplotlib.pyplot as plt
import numpy as np

# Гарантируем, что директория скрипта есть в sys.path для импорта features.py
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
  sys.path.insert(0, str(SCRIPT_DIR))

from features import aero_features  # noqa: F401 — нужен для unpickling FunctionTransformer


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="CLI для суррогатной оптимизации K = Cy/Cx по модели MLP 3x32 + nonlinear"
  )
  parser.add_argument(
      "--model",
      type=Path,
      default=SCRIPT_DIR / "mlp_3x32_nonlinear.joblib",
      help="Путь к .joblib файлу модели",
  )
  parser.add_argument(
      "--thickness",
      type=float,
      required=True,
      help="Относительная толщина профиля t (например, 0.18 для NACA 0018)",
  )
  parser.add_argument(
      "--alpha",
      type=float,
      default=None,
      help="Опционально: конкретный угол атаки α (град) для точечной проверки",
  )
  parser.add_argument(
      "--alpha-min",
      type=float,
      default=0.0,
      help="Нижняя граница сетки угла атаки, град",
  )
  parser.add_argument(
      "--alpha-max",
      type=float,
      default=18.0,
      help="Верхняя граница сетки угла атаки, град",
  )
  parser.add_argument(
      "--alpha-step",
      type=float,
      default=0.05,
      help="Шаг сетки по углу атаки, град",
  )
  parser.add_argument(
      "--no-plot",
      action="store_true",
      help="Не показывать график",
  )
  parser.add_argument(
      "--save-plot",
      type=Path,
      default=None,
      help="Опционально сохранить PNG-график",
  )
  return parser.parse_args()


def load_bundle(model_path: Path) -> tuple[object, object]:
  if not model_path.exists():
    raise FileNotFoundError(f"Файл модели не найден: {model_path}")

  bundle = joblib.load(model_path)
  if isinstance(bundle, dict):
    cy_model = bundle.get("cy")
    if cy_model is None:
      cy_model = bundle.get("cy_pipeline")
    cx_model = bundle.get("log10_cx")
    if cx_model is None:
      cx_model = bundle.get("log10_cx_pipeline")
    if cy_model is None or cx_model is None:
      raise KeyError(
          f"В файле модели нет ключей cy/log10_cx: {list(bundle.keys())}"
      )
    return cy_model, cx_model

  raise TypeError(f"Ожидался dict с моделями, получено: {type(bundle).__name__}")


def predict_pair(cy_model, cx_model, alphas: np.ndarray, thickness: float):
  thicknesses = np.full_like(alphas, fill_value=float(thickness), dtype=float)
  X = np.column_stack([alphas, thicknesses])
  cy_pred = np.asarray(cy_model.predict(X), dtype=float).ravel()
  cx_pred = np.power(10.0, np.asarray(cx_model.predict(X), dtype=float).ravel())
  k_pred = cy_pred / np.clip(cx_pred, 1e-8, None)
  return cy_pred, cx_pred, k_pred


def main() -> None:
  args = parse_args()

  # Проверка корректности сетки углов атаки
  if args.alpha_step <= 0:
    raise ValueError("--alpha-step должен быть положительным")
  if args.alpha_max < args.alpha_min:
    raise ValueError("--alpha-max не может быть меньше --alpha-min")

  # Предупреждения о выходе за область обучения/поляр
  train_t_min, train_t_max = 0.06, 0.24
  if not (train_t_min <= args.thickness <= train_t_max):
    print(
        f"Предупреждение: thickness={args.thickness:.3f} вне диапазона "
        f"обучающих профилей [{train_t_min:.2f}; {train_t_max:.2f}] — возможна экстраполяция."
    )

  polar_a_min, polar_a_max = -19.25, 19.25
  if args.alpha_min < polar_a_min or args.alpha_max > polar_a_max:
    print(
        f"Предупреждение: сетка α [{args.alpha_min}; {args.alpha_max}] выходит за "
        f"типовой диапазон поляр [{polar_a_min}; {polar_a_max}]°."
    )
  if args.alpha is not None and not (polar_a_min <= args.alpha <= polar_a_max):
    print(
        f"Предупреждение: --alpha={args.alpha:.2f}° вне типового диапазона "
        f"поляр [{polar_a_min}; {polar_a_max}]°."
    )

  cy_model, cx_model = load_bundle(args.model)

  n_steps = int(round((args.alpha_max - args.alpha_min) / args.alpha_step)) + 1
  alphas = args.alpha_min + np.arange(n_steps) * args.alpha_step
  alphas = alphas[alphas <= args.alpha_max + 1e-12]

  cy_pred, cx_pred, k_pred = predict_pair(
      cy_model, cx_model, alphas, args.thickness
  )

  idx_min = 0
  idx_max = int(np.argmax(k_pred))

  alpha_star = float(alphas[idx_max])
  k_max = float(k_pred[idx_max])
  cy_star = float(cy_pred[idx_max])
  cx_star = float(cx_pred[idx_max])

  corridor_mask = k_pred >= 0.95 * k_max
  if not np.any(corridor_mask):
    a_left = a_right = alpha_star
  else:
    a_left = float(alphas[corridor_mask].min())
    a_right = float(alphas[corridor_mask].max())

  print(
      f"Модель: MLP 3x32 + nonlinear | Re = 1e6 (суррогатная оптимизация K = Cy/Cx) | "
      f"thickness = {args.thickness:.3f} | сетка α: [{args.alpha_min:.1f}; {args.alpha_max:.1f}] "
      f"(шаг {args.alpha_step:g})"
  )
  print(
      f"Cy(α_min) = {cy_pred[idx_min]:.4f} | Cx(α_min) = {cx_pred[idx_min]:.5f} | "
      f"K(α_min) = {k_pred[idx_min]:.2f}"
  )

  alpha_pt = None
  k_pt = None
  if args.alpha is not None:
    alpha_pt = np.array([float(args.alpha)], dtype=float)
    cy_pt, cx_pt, k_pt_arr = predict_pair(
        cy_model, cx_model, alpha_pt, args.thickness
    )
    k_pt = float(k_pt_arr[0])
    print(
        f"Точка α = {args.alpha:.2f}°: Cy = {cy_pt[0]:.4f} | "
        f"Cx = {cx_pt[0]:.5f} | K = {k_pt:.2f}"
    )

  print(
      f"α* = {alpha_star:.2f}° | K_max = {k_max:.2f} "
      f"(Cy = {cy_star:.4f}, Cx = {cx_star:.5f})"
  )
  print(f"Коридор K >= 95% K_max: [{a_left:.2f}°; {a_right:.2f}°]")

  if not args.no_plot or args.save_plot is not None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.axvspan(
        a_left, a_right, color="lavender", alpha=0.6, label="Коридор ≥ 95% K_max"
    )
    ax.plot(
        alphas, k_pred, color="tab:green", linewidth=2.0, label="K(α) = Cy / Cx"
    )
    ax.scatter(
        [alpha_star],
        [k_max],
        color="black",
        marker="*",
        s=130,
        zorder=5,
        label=f"α* = {alpha_star:.2f}°",
    )
    if alpha_pt is not None and k_pt is not None:
      ax.scatter(
          [float(alpha_pt[0])],
          [k_pt],
          color="tab:orange",
          marker="o",
          s=70,
          zorder=6,
          label=f"α = {args.alpha:.2f}° (K = {k_pt:.2f})",
      )

    ax.set_title(
        f"MLP 3x32 + nonlinear | thickness = {args.thickness:.3f} | K_max = {k_max:.2f}"
    )
    ax.set_xlabel("α, град")
    ax.set_ylabel("K = Cy / Cx")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="best")
    plt.tight_layout()

    if args.save_plot is not None:
      args.save_plot.parent.mkdir(parents=True, exist_ok=True)
      plt.savefig(args.save_plot, dpi=150)
    if not args.no_plot:
      plt.show()


if __name__ == "__main__":
  main()
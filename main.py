"""Entry point for PIELM numerical experiments.

Usage:
    python main.py orbit_synthetic         # Synthetic circular orbit (no internet required)
    python main.py orbit_synthetic --gif   # Also save orbit_synthetic_iterations.gif
    python main.py orbit_apophis           # Apophis asteroid orbit via JPL Horizons
    python main.py orbit_apophis --gif     # Also save orbit_apophis_iterations.gif
    python main.py helmholtz               # 1D Helmholtz PDE solved with PIELM
    python main.py spline_pinn             # 1D PINN with partial noisy observations
"""
import argparse
import inspect

EXPERIMENTS = {
    'orbit_synthetic': 'experiments.orbit_synthetic',
    'orbit_apophis':   'experiments.orbit_apophis',
    'helmholtz':       'experiments.helmholtz',
    'spline_pinn':     'experiments.spline_pinn',
}


def main():
    parser = argparse.ArgumentParser(description='PIELM experiments')
    parser.add_argument('experiment', choices=list(EXPERIMENTS), help='Which experiment to run')
    parser.add_argument('--gif', action='store_true',
                        help='Save a GIF animating the predicted orbit across iterations '
                             '(orbit experiments only; requires Pillow)')
    args = parser.parse_args()

    module_path = EXPERIMENTS[args.experiment]
    module = __import__(module_path, fromlist=['run'])

    if 'save_gif' in inspect.signature(module.run).parameters:
        module.run(save_gif=args.gif)
    else:
        module.run()


if __name__ == '__main__':
    main()

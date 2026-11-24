# Convergence of entropy-conservative summation-by-parts discretizations to smooth solutions of hyperbolic conservation laws

[![License: MIT](https://img.shields.io/badge/License-MIT-success.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21672279.svg)](https://zenodo.org/doi/10.5281/zenodo.21672279)

This repository contains information and code to reproduce the results presented
in the article
```bibtex
@online{ranocha2026convergence,
  title={Convergence of entropy-conservative summation-by-parts
         discretizations to smooth solutions of hyperbolic
         conservation laws},
  author={Ranocha, Hendrik},
  year={2026},
  month={07},
  eprint={2607.27049},
  eprinttype={arxiv},
  eprintclass={math.NA},
  doi={10.48550/arXiv.2607.27049}
}
```

If you find these results useful, please cite the article mentioned above. If you
use the implementations provided here, please **also** cite this repository as
```bibtex
@misc{ranocha2026convergenceRepro,
  title={Reproducibility repository for
         "{C}onvergence of entropy-conservative summation-by-parts
         discretizations to smooth solutions of hyperbolic
         conservation laws"},
  author={Ranocha, Hendrik},
  year={2026},
  howpublished={\url{https://github.com/ranocha/2026_convergence_sbp}},
  doi={10.5281/zenodo.21672279}
}
```

## Abstract

Although entropy-based summation-by-parts (SBP) discretizations of hyperbolic conservation laws are widely used for their robustness and stability properties, there are very few results on their convergence.
We extend a recent convergence analysis of Worku, Del Rey Fernández, and Zingg (2026, [DOI: 10.48550/arXiv.2603.18369](https://doi.org/10.48550/arXiv.2603.18369)) in two ways.
First, instead of allowing only hyperbolic conservation laws whose fluxes are homogeneous and have globally bounded second derivatives (a restriction essentially to linear or quadratic fluxes), we consider general hyperbolic systems with strictly convex entropy and source terms depending on time and space.
Second, instead of requiring a special class of SBP operators, we consider a general framework of diagonal-norm SBP operators on curved meshes, including finite differences, continuous and discontinuous Galerkin methods.
Since the error analysis is based on a discrete relative entropy, it is restricted to smooth solutions.
To enable a unified treatment of conservation laws, we restrict the analysis to periodic boundary conditions.
Numerical results demonstrate that the predicted convergence rates are sharp in general, but can be improved for special cases such as discontinuous Galerkin methods with even polynomial degree and multi-block finite difference methods.
An optimal analysis is expected to require more sophisticated arguments specialized to the class of methods instead of the general framework of SBP operators used in this work.


## Numerical experiments

To reproduce the numerical experiments presented in this article, you need
to install [Julia](https://julialang.org/).
The numerical experiments presented in this article were performed using
Julia v1.10.11 and v1.10.14 on a MacBook Pro (Apple M series).

First, you need to download this repository, e.g., by cloning it with `git`
or by downloading an archive via the GitHub interface. Then, you need to start
Julia in the `code` directory of this repository and follow the instructions
described in the `README.md` file therein.


## Author

- [Hendrik Ranocha](https://ranocha.de) (Johannes Gutenberg University Mainz, Germany)


## License

The code in this repository is published under the MIT license, see the
`LICENSE` file.


## Disclaimer

Everything is provided as is and without warranty. Use at your own risk!

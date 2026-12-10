# Pipeline schematic

`pipeline_schematic.tex` is a standalone TikZ figure. It compiles to a vector PDF, `pipeline_schematic.pdf`. A copy is in `../image/`.

Build with `tectonic pipeline_schematic.tex` or `pdflatex pipeline_schematic.tex`. Run it from this folder so `icons/pdf/*.pdf` resolves.

Use in the paper:

```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{image/pipeline_schematic.pdf}
  \caption{\textbf{Energy-conditioned, neighbour-anchored flow matching for crystal generation.}
  \textbf{a}, A target total energy $e^\star$ retrieves the $k$ training crystals with the
  closest total energy. \textbf{b}, A frozen, pretrained equivariant MLIP encodes the retrieved
  crystal into a per-atom node field. This is mean-pooled into a VAE latent $z$ and concatenated
  with a 50-function Gaussian basis expansion of $e^\star$ to give the condition
  $c\in\mathbb{R}^{434}$. MLP heads predict element identities and lattice parameters.
  \textbf{c}, The source state keeps the neighbour's atom count and fractional coordinates and
  convexly blends type features and lattice with the prediction ($w=0.6$).
  \textbf{d}, A conditional flow-matching model integrates the source to a crystal with 100 Euler
  steps. Its velocity network is the MLIP backbone with the last two blocks fine-tuned.
  Fractional coordinates move along the shortest path on the torus.
  \textbf{e}, Generated crystals are optionally relaxed with the MLIP and scored for property
  fidelity, validity and distributional match.}
\end{figure*}
```

Terminology lives in one macro, `\MLIP`, at the top of the `.tex`. Panel titles are plain text.

## Icons

All icons are [Phosphor Icons](https://github.com/phosphor-icons/core), duotone weight, version 2.1.1, MIT licence (`icons/LICENSE-phosphor-icons.txt`). They are downloaded as published SVG vectors, recoloured to the stage palette, and converted to vector PDF with `cairosvg`. Nothing is rasterised or generated.

`python build_icons.py` re-downloads them (`pip install cairosvg`). The originals are in `icons/svg/`, and the PDFs used by LaTeX are in `icons/pdf/`.

The MIT licence needs the copyright notice kept with the icons. If the journal wants one, add "Icons: Phosphor Icons (MIT)" to the acknowledgements or the figure credits.

The unit-cell drawings are TikZ code with schematic atom positions, not data.

## Second figure: crystal-graph targeting

`pipeline_schematic_graph_targeting.tex` builds `pipeline_schematic_graph_targeting.pdf`, which is also copied to `../image/`. It uses the same icon set, with colour variants named `icons/pdf/<name>_<colour>.pdf`.

Suggested caption:

```latex
\caption{\textbf{Energy-gradient targeting of retrieved crystal graphs before flow matching.}
\textbf{a}, For a target total energy $e^\star$, a pool of energy-nearest training crystals is
embedded as crystal-graph descriptors (role-resolved MLIP node moments, periodic radial histograms,
stoichiometry, cell). A validation-gated compatibility score and MaxMin farthest-point sampling
select $k=5$ structurally diverse candidates.
\textbf{b}, Each candidate is moved towards the constant-energy manifold $E(G)=e^\star$ by
barrier-protected damped Gauss--Newton steps on coordinates and cell strain, using live MLIP
energies, forces and stress. Node features are re-extracted for the targeted graph $G_\star$.
\textbf{c}, A frozen latent prior encodes $G_\star$, optionally applies a validation-gated latent
energy ascent, and predicts composition and lattice from the condition $c=[z\,\|\,\phi(e^\star)]$.
\textbf{d}, The source is a convex blend of $G_\star$ and the prediction ($w=0.6$) and is integrated
by conditional flow matching (100 Euler steps).
\textbf{e}, All candidates are scored with the MLIP and the one with the smallest
$|E(\hat G)-e^\star|$ is returned, without access to the true structure.}
```

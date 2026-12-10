"""Publication-grade CIF rendering (matplotlib 3D) + 3Dmol.js HTML viewer helpers."""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np

# CPK-ish palette (Z -> hex)
CPK = {
    1: "#ffffff",
    5: "#ffb5b5",
    6: "#909090",
    7: "#3050f8",
    8: "#ff0d0d",
    9: "#90e050",
    15: "#ff8000",
    16: "#ffff30",
    17: "#1ff01f",
    26: "#e06633",
    27: "#f090a0",
    28: "#50d050",
    29: "#c88033",
    30: "#7d80b0",
    40: "#94e0e0",
    42: "#54b5b5",
    44: "#248f8f",
    45: "#0a7d8c",
    46: "#006985",
    47: "#c0c0c0",
    48: "#ffd98f",
    72: "#4dc2ff",
    73: "#4da6ff",
    74: "#2194d6",
}


def load_atoms(cif: str | Path):
    from ase.io import read

    p = Path(cif)
    if p.is_file():
        return read(str(p))
    # CIF text
    import io
    from ase.io import read as aread

    return aread(io.StringIO(str(cif)), format="cif")


def geometry_stats(atoms) -> dict:
    from ase.neighborlist import natural_cutoffs, neighbor_list

    n = len(atoms)
    if n < 2:
        return {"n_atoms": n, "min_dist": float("nan"), "volume": float(atoms.get_volume()), "density": float("nan")}
    d = neighbor_list("d", atoms, 3.0)
    min_dist = float(d.min()) if len(d) else 3.0
    vol = float(atoms.get_volume())
    mass = float(atoms.get_masses().sum())
    dens = mass / (vol * 0.602214)  # g/cm^3 approx (u / Å^3)
    return {"n_atoms": n, "min_dist": min_dist, "volume": vol, "density": dens}


def _bonds(atoms, mult: float = 1.15):
    from ase.neighborlist import natural_cutoffs, neighbor_list

    i, j = neighbor_list("ij", atoms, natural_cutoffs(atoms, mult=mult))
    m = i < j
    return i[m], j[m]


def draw_structure_intracell(ax, atoms, *, bond_mult: float = 1.25, elev: float = 18, azim: float = 35, title: str = ""):
    """Like draw_structure but bonds use intra-cell distances only (no MIC wrap bonds)."""
    from ase.neighborlist import natural_cutoffs, neighbor_list

    iso = atoms.copy()
    iso.set_pbc(False)
    pos = iso.get_positions()
    Z = iso.get_atomic_numbers()
    c = pos.mean(axis=0)
    p = pos - c
    cell = np.asarray(atoms.cell, dtype=float)
    view = np.array(
        [
            np.cos(np.radians(azim)) * np.cos(np.radians(elev)),
            np.sin(np.radians(azim)) * np.cos(np.radians(elev)),
            np.sin(np.radians(elev)),
        ]
    )
    depth = p @ view
    dmin, dmax = float(depth.min()), float(depth.max())
    span = max(dmax - dmin, 1e-6)
    cut = natural_cutoffs(iso, mult=bond_mult)
    i, j = neighbor_list("ij", iso, cut, self_interaction=False)
    m = i < j
    i, j = i[m], j[m]
    for a, b in zip(i, j):
        ax.plot(
            [p[a, 0], p[b, 0]],
            [p[a, 1], p[b, 1]],
            [p[a, 2], p[b, 2]],
            color="#666666",
            lw=0.7,
            alpha=0.55,
            zorder=1,
        )
    for idx in range(len(iso)):
        col = CPK.get(int(Z[idx]), "#bbbbbb")
        shade = 0.55 + 0.45 * (depth[idx] - dmin) / span
        rgb = tuple(int(col[k : k + 2], 16) / 255.0 * shade for k in (1, 3, 5))
        r = 0.35 if int(Z[idx]) > 1 else 0.22
        ax.scatter(
            [p[idx, 0]],
            [p[idx, 1]],
            [p[idx, 2]],
            c=[rgb],
            s=35 * r * 4,
            edgecolors="k",
            linewidths=0.15,
            depthshade=False,
            zorder=2,
        )
    o = -c
    corners = []
    for ia in (0, 1):
        for ib in (0, 1):
            for ic in (0, 1):
                corners.append(o + ia * cell[0] + ib * cell[1] + ic * cell[2])
    corners = np.asarray(corners)
    edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (4, 5), (4, 6), (3, 7), (5, 7), (6, 7)]
    for a, b in edges:
        ax.plot(
            [corners[a, 0], corners[b, 0]],
            [corners[a, 1], corners[b, 1]],
            [corners[a, 2], corners[b, 2]],
            color="#222222",
            lw=0.9,
            alpha=0.85,
            zorder=0,
        )
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_facecolor("white")
    mins = p.min(axis=0)
    maxs = p.max(axis=0)
    ctr = (mins + maxs) / 2
    rad = float(np.max(maxs - mins) * 0.55 + 1e-6)
    ax.set_xlim(ctr[0] - rad, ctr[0] + rad)
    ax.set_ylim(ctr[1] - rad, ctr[1] + rad)
    ax.set_zlim(ctr[2] - rad, ctr[2] + rad)
    if title:
        ax.set_title(title, fontsize=9, fontweight="bold")


def draw_structure(ax, atoms, *, elev: float = 18, azim: float = 35, title: str = ""):
    """Draw one periodic cell on a matplotlib 3D axes (white bg, CPK, bonds, cell box)."""
    pos = atoms.get_positions()
    Z = atoms.get_atomic_numbers()
    # center for viewing
    c = pos.mean(axis=0)
    p = pos - c
    cell = np.asarray(atoms.cell, dtype=float)
    # depth shading via camera direction
    view = np.array([np.cos(np.radians(azim)) * np.cos(np.radians(elev)),
                     np.sin(np.radians(azim)) * np.cos(np.radians(elev)),
                     np.sin(np.radians(elev))])
    depth = p @ view
    dmin, dmax = float(depth.min()), float(depth.max())
    span = max(dmax - dmin, 1e-6)

    # bonds
    bi, bj = _bonds(atoms)
    for a, b in zip(bi, bj):
        ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], [p[a, 2], p[b, 2]],
                color="#666666", lw=0.7, alpha=0.55, zorder=1)

    # atoms
    for i in range(len(atoms)):
        col = CPK.get(int(Z[i]), "#bbbbbb")
        shade = 0.55 + 0.45 * (depth[i] - dmin) / span
        # darken by depth
        rgb = tuple(int(col[j:j + 2], 16) / 255.0 * shade for j in (1, 3, 5))
        r = 0.35 if int(Z[i]) > 1 else 0.22
        ax.scatter([p[i, 0]], [p[i, 1]], [p[i, 2]], c=[rgb], s=35 * r * 4,
                   edgecolors="k", linewidths=0.15, depthshade=False, zorder=2)

    # unit-cell wireframe (origin-centered cell corners relative to center)
    # corners of parallelepiped with origin at atoms.cell origin, then subtract c
    o = -c
    corners = []
    for ia in (0, 1):
        for ib in (0, 1):
            for ic in (0, 1):
                corners.append(o + ia * cell[0] + ib * cell[1] + ic * cell[2])
    corners = np.asarray(corners)
    edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (4, 5), (4, 6), (3, 7), (5, 7), (6, 7)]
    for a, b in edges:
        ax.plot([corners[a, 0], corners[b, 0]], [corners[a, 1], corners[b, 1]], [corners[a, 2], corners[b, 2]],
                color="#222222", lw=0.9, alpha=0.85, zorder=0)

    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_facecolor("white")
    # equal aspect
    mins = p.min(axis=0)
    maxs = p.max(axis=0)
    ctr = 0.5 * (mins + maxs)
    rmax = float(np.max(maxs - mins)) * 0.55 + 1.0
    ax.set_xlim(ctr[0] - rmax, ctr[0] + rmax)
    ax.set_ylim(ctr[1] - rmax, ctr[1] + rmax)
    ax.set_zlim(ctr[2] - rmax, ctr[2] + rmax)
    if title:
        ax.set_title(title, fontsize=9, pad=2)


def render_pair_figure(
    pairs: list[dict],
    out_png: Path,
    out_pdf: Path | None = None,
    *,
    dpi: int = 300,
):
    """pairs: [{true_cif, gen_cif, title_left, title_right, caption}] — one row per pair."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    n = len(pairs)
    fig = plt.figure(figsize=(10, 3.2 * n), facecolor="white")
    for r, item in enumerate(pairs):
        ax_t = fig.add_subplot(n, 2, 2 * r + 1, projection="3d", facecolor="white")
        ax_g = fig.add_subplot(n, 2, 2 * r + 2, projection="3d", facecolor="white")
        at = load_atoms(item["true_cif"])
        ag = load_atoms(item["gen_cif"])
        draw_structure(ax_t, at, title=item.get("title_left", "Ground-truth ARC"))
        draw_structure(ax_g, ag, title=item.get("title_right", "Generated Ab32"))
        # caption under the row via fig text
        fig.text(0.5, 1.0 - (r + 0.98) / n, item.get("caption", ""), ha="center", va="top",
                 fontsize=7.5, family="DejaVu Sans", wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", facecolor="white")
    if out_pdf is not None:
        fig.savefig(out_pdf, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def atoms_to_cif_text(atoms) -> str:
    import io
    from ase.io import write

    buf = io.BytesIO()
    write(buf, atoms, format="cif")
    return buf.getvalue().decode("utf-8", errors="replace")


def write_3dmol_html(pairs: list[dict], out_html: Path):
    """Interactive side-by-side viewer (3Dmol.js CDN). pairs need true_cif/gen_cif paths or text + labels."""
    blocks = []
    for k, item in enumerate(pairs):
        at = load_atoms(item["true_cif"])
        ag = load_atoms(item["gen_cif"])
        ct = html.escape(atoms_to_cif_text(at))
        cg = html.escape(atoms_to_cif_text(ag))
        cap = html.escape(item.get("caption", ""))
        blocks.append(
            f"""
<section style="margin:24px 0;padding:12px;border:1px solid #ddd;border-radius:8px;">
  <div style="font:14px/1.4 system-ui,sans-serif;margin-bottom:8px;">{cap}</div>
  <div style="display:flex;gap:12px;flex-wrap:wrap;">
    <div style="flex:1;min-width:320px;">
      <div style="font:12px system-ui;margin-bottom:4px;">Ground-truth ARC</div>
      <div id="v{k}a" style="height:360px;width:100%;position:relative;"></div>
    </div>
    <div style="flex:1;min-width:320px;">
      <div style="font:12px system-ui;margin-bottom:4px;">Generated Ab32</div>
      <div id="v{k}b" style="height:360px;width:100%;position:relative;"></div>
    </div>
  </div>
  <script>
  (function() {{
    var va = $3Dmol.createViewer("v{k}a", {{backgroundColor: "white"}});
    var vb = $3Dmol.createViewer("v{k}b", {{backgroundColor: "white"}});
    va.addModel(`{ct}`, "cif"); va.setStyle({{}}, {{stick:{{radius:0.12}}, sphere:{{scale:0.25}}}});
    va.addUnitCell(); va.zoomTo(); va.render();
    vb.addModel(`{cg}`, "cif"); vb.setStyle({{}}, {{stick:{{radius:0.12}}, sphere:{{scale:0.25}}}});
    vb.addUnitCell(); vb.zoomTo(); vb.render();
  }})();
  </script>
</section>
"""
        )
    page = f"""<!DOCTYPE html>
<html><head>
<meta charset="utf-8"/>
<title>Ab32 showcase 3D viewer</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.1.0/3Dmol-min.js"></script>
</head>
<body style="margin:16px;background:#fafafa;">
<h1 style="font:20px system-ui;">JEPA-Latent-CFM → Ab32 showcase</h1>
<p style="font:13px system-ui;color:#444;">Rotate with the mouse. CIF pairs also live in <code>showcase_cifs/</code> for VESTA.</p>
{''.join(blocks)}
</body></html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page)


def render_grid_figure(
    rows: list[dict],
    out_png: Path,
    out_pdf: Path | None = None,
    *,
    dpi: int = 300,
    col_keys: list[str] | None = None,
    col_titles: list[str] | None = None,
):
    """Multi-column structure grid.

    Each ``rows[i]`` is ``{caption, panels: {key: cif_path, ...}, panel_notes: {key: str}}``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    col_keys = col_keys or ["pre", "ab31", "ab32_v2", "final"]
    col_titles = col_titles or [
        "As-Assembled (PORMake)",
        "Uncoupled Chunk Flow",
        "SHCF (Rigid-Noise Prior)",
        "SHCF (Ours)",
    ]
    n_r, n_c = len(rows), len(col_keys)
    # Dedicated caption strip above each structure row (avoids title/header collisions).
    height_ratios = []
    for _ in range(n_r):
        height_ratios.extend([0.32, 1.0])
    fig = plt.figure(figsize=(3.0 * n_c, 4.65 * n_r), facecolor="white")
    gs = fig.add_gridspec(2 * n_r, n_c, height_ratios=height_ratios, hspace=0.55, wspace=0.28)
    for r, item in enumerate(rows):
        panels = item.get("panels") or {}
        notes = item.get("panel_notes") or {}
        ax_cap = fig.add_subplot(gs[2 * r, :])
        ax_cap.axis("off")
        ax_cap.text(
            0.5, 0.55, item.get("caption", ""),
            ha="center", va="center", fontsize=9, fontweight="bold",
            transform=ax_cap.transAxes,
        )
        for c, key in enumerate(col_keys):
            ax = fig.add_subplot(gs[2 * r + 1, c], projection="3d", facecolor="white")
            cif = panels.get(key)
            title = col_titles[c]
            note = notes.get(key, "")
            if cif and Path(cif).is_file():
                try:
                    atoms = load_atoms(cif)
                    draw_structure(ax, atoms, title=f"{title}\n{note}" if note else title)
                except Exception as e:  # noqa: BLE001
                    ax.set_axis_off()
                    ax.text2D(0.5, 0.5, f"load fail\n{e}", transform=ax.transAxes, ha="center", fontsize=7)
            else:
                ax.set_axis_off()
                ax.text2D(0.5, 0.5, f"{title}\n(missing CIF)", transform=ax.transAxes, ha="center", fontsize=8)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(top=0.92, bottom=0.04)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    if out_pdf is not None:
        fig.savefig(out_pdf, dpi=dpi, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)


def write_3dmol_multiview_html(rows: list[dict], out_html: Path, *, col_keys=None, col_titles=None):
    """3Dmol.js multi-panel viewer (Pre/True | Ab31 | Ab32-v2 | Ab32-Final) per showcase MOF."""
    col_keys = col_keys or ["pre", "ab31", "ab32_v2", "final"]
    col_titles = col_titles or [
        "As-Assembled (PORMake)",
        "Uncoupled Chunk Flow",
        "SHCF (Rigid-Noise Prior)",
        "SHCF (Ours)",
    ]
    sections = []
    for k, item in enumerate(rows):
        panels = item.get("panels") or {}
        notes = item.get("panel_notes") or {}
        cap = html.escape(item.get("caption", ""))
        cols_html = []
        scripts = []
        for c, key in enumerate(col_keys):
            cif = panels.get(key)
            title = html.escape(col_titles[c])
            note = html.escape(str(notes.get(key, "")))
            vid = f"v{k}c{c}"
            if cif and Path(cif).is_file():
                try:
                    cif_txt = html.escape(atoms_to_cif_text(load_atoms(cif)))
                except Exception:
                    cif_txt = ""
            else:
                cif_txt = ""
            cols_html.append(
                f"""
    <div style="flex:1;min-width:260px;">
      <div style="font:12px system-ui;margin-bottom:4px;"><b>{title}</b><br/>{note}</div>
      <div id="{vid}" style="height:340px;width:100%;position:relative;background:#fff;border:1px solid #eee;"></div>
    </div>"""
            )
            if cif_txt:
                scripts.append(
                    f"""
    var v{k}c{c} = $3Dmol.createViewer("{vid}", {{backgroundColor: "white"}});
    v{k}c{c}.addModel(`{cif_txt}`, "cif");
    v{k}c{c}.setStyle({{}}, {{stick:{{radius:0.12}}, sphere:{{scale:0.25}}}});
    v{k}c{c}.addUnitCell(); v{k}c{c}.zoomTo(); v{k}c{c}.render();"""
                )
        # sync rotate: copy view matrix from first live viewer to others on mouseup
        sync = f"""
    var viewers = [{', '.join(f'v{k}c{c}' for c in range(len(col_keys)) if panels.get(col_keys[c]) and Path(panels[col_keys[c]]).is_file())}];
    if (viewers.length > 1) {{
      var root = viewers[0];
      setInterval(function() {{
        var view = root.getView();
        for (var i = 1; i < viewers.length; i++) {{ viewers[i].setView(view); viewers[i].render(); }}
      }}, 200);
    }}"""
        sections.append(
            f"""
<section style="margin:28px 0;padding:14px;border:1px solid #ddd;border-radius:8px;background:#fff;">
  <div style="font:14px/1.4 system-ui,sans-serif;margin-bottom:10px;">{cap}</div>
  <div style="display:flex;gap:10px;flex-wrap:wrap;">{''.join(cols_html)}</div>
  <script>(function() {{{''.join(scripts)}{sync}}})();</script>
</section>"""
        )
    page = f"""<!DOCTYPE html>
<html><head>
<meta charset="utf-8"/>
<title>Ab32-Final multi-ablation 3D viewer</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.1.0/3Dmol-min.js"></script>
</head>
<body style="margin:16px;background:#f7f7f7;">
<h1 style="font:20px system-ui;">Ab32-Final vs Ab31 vs Ab32-v2 vs Pre/True</h1>
<p style="font:13px system-ui;color:#444;">
Rotate any panel — views sync within each MOF row. CIFs exported under <code>showcase_cifs/</code> for VESTA.
</p>
{''.join(sections)}
</body></html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page)

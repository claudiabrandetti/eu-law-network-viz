"""Refresh the static visualization files served from public/."""

import json
from shutil import copyfile


from scripts import ROOT


def render_network(stage, acts, diffusion, edges, *, model):
    template = (ROOT / "visualization/network_template.html").read_text(encoding="utf-8")
    scores = diffusion.set_index("celex")
    nodes = []
    for row in acts.to_dict("records"):
        key = row["celex"]
        score = scores.loc[key]
        levels = ("L1", "L2", "L3", "L4")
        local = {k: row["lamf_"+k] for k in levels}
        nodes.append(dict(id=key, title=row["title"], eu=key.startswith("3"),
                          H=row["hybridity_score"], H_local=row["hybridity_score"],
                          H_global=float(score.H_global), H_delta=float(score.H_delta),
                          n=row["n_articles"], n_unassigned=row["n_unassigned"],
                          lamf=local, lamf_loc=local, dom=row["dom"], dominant_lamf=row["dominant_lamf"],
                          lamf_glob={k:float(score["lamf_glob_"+k]) for k in levels}))
    links = [dict(s=e.src_slug, t=e.dst_slug, type=e.type, family=e.family, w=float(e.w))
             for e in edges.itertuples()]
    for marker, payload in [("const NODES  = [];",nodes), ("const EDGES=[];",links)]:
        if template.count(marker) != 1:
            raise ValueError(f"Expected template marker {marker}")
        template = template.replace(marker, marker.replace("[]", json.dumps(payload, allow_nan=False)))
    template = template.replace("<!-- CLASSIFICATION_MODEL -->", model)
    (stage / "index.html").write_text(template, encoding="utf-8")


def build_public(root=ROOT, *, model="GPT-6 Luna", folder=None):
    """Render the procurement site from the deterministic tables."""
    import pandas as pd
    folder = folder or root / "data/output/luna/appalti_it"
    public = root / "public"
    public.mkdir(exist_ok=True)
    tables = [pd.read_csv(folder / name, float_precision="round_trip")
              for name in ("nodes_hybridity.csv", "nodes_diffusion.csv", "diffusion_edges.csv")]
    render_network(public, *tables, model=model)
    for name in ("splits.json", "heatmaps.json"):
        copyfile(folder / name, public / name)


if __name__ == "__main__":
    build_public()

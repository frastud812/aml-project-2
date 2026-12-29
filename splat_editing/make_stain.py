# Parte 2, passo 3: prototipo del difetto "stain" (macchia di colore sbagliato sulla superficie).
#
# COSA FA
#   1. Ricostruisce la superficie dell'oggetto dalle sagome delle 168 viste di training (surface.py).
#   2. Sceglie un punto della superficie: in una zona piatta e ben visibile nelle viste escluse.
#   3. Crea la macchia nello stesso punto in due modi, per confrontarli:
#        layer     si AGGIUNGE uno strato di gaussiane piccole appoggiato sulla superficie: forma e bordi li decidiamo noi;
#        recolor   si RICOLORANO le gaussiane esistenti vicine al punto (il metodo descritto nella traccia).
#   4. Per le viste escluse in cui la macchia si vede meglio, la trasferisce sulla foto vera e calcola la maschera.
#
# COME SI METTE LA MACCHIA SULLA FOTO
# La macchia esiste solo nello splat, ma la vogliamo sulla foto vera. Dalla stessa posa della foto si fanno due render:
#        A = splat originale, senza macchia
#        B = splat con la macchia
# A e B sono uguali ovunque tranne che nella macchia, quindi B - A dice di quanto la macchia cambia ogni pixel. Questo
# cambiamento si somma alla foto:
#        foto con la macchia = foto + (B - A)
# Non si usa direttamente B perche' e' un render: tutta l'immagine, non solo la macchia, sarebbe un po' diversa da una
# foto. Al test invece il modello riceve foto. Il reference e' quello stimato da SplatPose al passo 1.
#
# MASCHERA
# Render con le gaussiane della macchia bianche, tutte le altre nere e lo sfondo nero.
# Sopra 0.5 il pixel è considerato difettoso.
#
# USO (dalla cartella del repo)
#   python splat_editing/make_stain.py -c <nome_classe> -splat_dir <cartella dello splat> -out <cartella di uscita>
#
# FILE PRODOTTI, per ogni metodo (cartelle layer/ e recolor/)
#   train_XXX_image.png   foto con la macchia
#   train_XXX_mask.png    maschera (bianco = difetto)
# e nella cartella principale
#   train_XXX_ref.png     reference del passo 1, lo stesso per i due metodi
#   prototype.png         figura di confronto
#   stain.json            punto, raggio, colore, viste e pixel della macchia; scritto per ultimo
import os
import sys
import json
import math
import argparse

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)   # per importare i moduli del repo anche lanciando lo script da questa cartella

from splat_editing.heldout_poses import FAILED_ROT_DEG, blender_to_w2c, view_number
from splat_editing.surface import carve, project, splat_density, surface_points

SH_C0 = 0.28209479177387814   # nel .ply il colore e' salvato come (colore - 0.5) / SH_C0


def quaternions_to_matrices(q):
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1).reshape(-1, 3, 3)


def quaternions_from_normals(normals):
    # Rotazione (w, x, y, z) che porta l'asse z della gaussiana sulla normale: l'asse corto esce dalla superficie
    q = np.stack([1 + normals[:, 2], -normals[:, 1], normals[:, 0], np.zeros(len(normals))], axis=1)
    q[normals[:, 2] < -0.9999] = [0, 1, 0, 0]           # normale opposta a z: mezzo giro attorno a x
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def blob_points(points, normals, center, normal, radius, rng):
    # Ritorna gli indici dei punti della superficie coperti dalla macchia.
    # Il contorno della macchia è un cerchio dal bordo deformato in maniera casuale, in modo da creare macchie "irregolari".
    a = np.cross(normal, [0.0, 0.0, 1.0] if abs(normal[2]) < 0.9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(normal, a)
    d = points - center
    u, v, h = d @ a, d @ b, d @ normal
    angle = np.arctan2(v, u)
    outline = 1 + sum(rng.uniform(0, 0.22 / math.sqrt(k)) * np.cos(k * angle + rng.uniform(0, 2 * math.pi))
                      for k in range(2, 7))
    return np.where((np.hypot(u, v) < radius * outline) & (np.abs(h) < 0.5 * radius) & (normals @ normal > 0.5))[0]


def flatness(points, normals, i, radius):
    # Quanto la superficie e' piatta attorno al punto i: 1 = tutte le normali uguali
    near = np.linalg.norm(points - points[i], axis=1) < radius
    return float((normals[near] @ normals[i]).mean())


def save_figure(rows, path):
    # Una riga per vista e metodo: foto, foto con la macchia, ingrandimento, maschera, reference
    from matplotlib.figure import Figure
    titles = ["foto originale", "foto con la macchia", "ingrandimento", "maschera", "reference (passo 1)"]
    fig = Figure(figsize=(15, 3.2 * len(rows)), layout="constrained")
    axs = fig.subplots(len(rows), 5, squeeze=False)
    for r, (label, photo, image, mask, ref) in enumerate(rows):
        ys, xs = np.nonzero(mask)
        size = max(np.ptp(ys), np.ptp(xs), 30) if len(ys) else mask.shape[0] // 2
        cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (mask.shape[0] // 2, mask.shape[1] // 2)
        y0, x0 = max(cy - size, 0), max(cx - size, 0)
        for c, im in enumerate([photo, image, image[y0:cy + size, x0:cx + size], mask, ref]):
            axs[r, c].imshow(im, **({"cmap": "gray", "vmin": 0, "vmax": 1} if im.ndim == 2 else {}))
            axs[r, c].set_xticks([]), axs[r, c].set_yticks([])
            if r == 0:
                axs[r, c].set_title(titles[c])
        axs[r, 0].set_ylabel(label)
    fig.savefig(path, dpi=80)


def main():
    parser = argparse.ArgumentParser(description="Prototipo del difetto stain")
    parser.add_argument("-c", "-classname", required=True, help="classe di MAD-Sim, es. 07Owl")
    parser.add_argument("-splat_dir", required=True, help="cartella dello splat del passo 0, con i risultati dei passi 1 e 2")
    parser.add_argument("-out", required=True, help="cartella in cui salvare i risultati")
    parser.add_argument("-seed", type=int, default=0, help="decide punto, forma e colore della macchia")
    parser.add_argument("-radius", type=float, default=0.05, help="raggio della macchia / lato piu' lungo dell'oggetto")
    parser.add_argument("-color", type=float, nargs=3, default=None, help="colore RGB in [0, 1]; se manca e' casuale")
    parser.add_argument("-views", type=int, default=4, help="viste escluse su cui trasferire la macchia")
    parser.add_argument("-min_mask_px", type=int, default=150, help="pixel minimi della macchia per usare una vista")
    parser.add_argument("-min_views", type=int, default=10, help="recolor: viste minime in cui si vede una gaussiana")
    parser.add_argument("-k", type=int, default=175, help="passi di raffinamento usati al passo 1")
    parser.add_argument("-gauss_iters", type=int, default=30000, help="iterazioni dello splat da caricare")
    parser.add_argument("-data_path", default="MAD-Sim_3dgs/", help="cartella con i dati nel formato del 3DGS")
    parser.add_argument("-data_dir", default="MAD-Sim/", help="cartella di MAD-Sim, da cui si leggono le foto")
    args = parser.parse_args()

    # Import qui e non in cima: richiedono la GPU e le estensioni CUDA
    import torch
    from PIL import Image
    from gaussian_splatting.arguments import ModelParams, PipelineParams, get_combined_args
    from gaussian_splatting.gaussian_renderer import render
    from gaussian_splatting.scene import GaussianModel
    from gaussian_splatting.scene.cameras import Camera

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    # -------------------------------------------------------------------------------------------------------------
    # 1. Dati dei passi precedenti: split (passo 0), pose fallite (passo 1), visibilita' delle gaussiane (passo 2).
    # -------------------------------------------------------------------------------------------------------------
    poses_dir = os.path.join(args.splat_dir, f"heldout_poses_k{args.k}")
    with open(os.path.join(args.splat_dir, "split.json")) as f:
        split = json.load(f)
    with open(os.path.join(args.data_path, args.c, "transforms_train.json")) as f:
        transforms = json.load(f)
    all_poses = {view_number(fr["file_path"]): fr["transform_matrix"] for fr in transforms["frames"]}
    train_w2cs = [blender_to_w2c(all_poses[view_number(t["file_path"])]) for t in split["train"]]

    heldout = {}                                        # viste escluse con posa riuscita: nome -> camera vera
    for t in split["heldout"]:
        name = os.path.basename(t["file_path"])
        with open(os.path.join(poses_dir, name + ".json")) as f:
            if json.load(f)["rot_deg"] <= FAILED_ROT_DEG:
                heldout[name] = blender_to_w2c(t["transform_matrix"])
    print(f"{len(train_w2cs)} viste di training, {len(heldout)} viste escluse con posa riuscita")

    def load(path):
        return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255

    photo_dir = os.path.join(args.data_dir, args.c, "train", "good")
    photo_files = {view_number(p): os.path.join(photo_dir, p) for p in os.listdir(photo_dir) if p.endswith(".png")}

    def photo(name):
        return load(photo_files[view_number(name)])

    height, width = photo(next(iter(heldout))).shape[:2]
    fovx = transforms["camera_angle_x"]
    focal = width / (2 * math.tan(fovx / 2))
    fovy = 2 * math.atan(height / (2 * focal))

    # -------------------------------------------------------------------------------------------------------------
    # 2. Lo splat e il renderer.
    # -------------------------------------------------------------------------------------------------------------
    model_parser = argparse.ArgumentParser(description="Testing script parameters")
    model = ModelParams(model_parser, sentinel=True)
    pipeline = PipelineParams(model_parser)
    model_args = get_combined_args(model_parser, my_cmdline=["-w", "--eval", "-m", args.splat_dir])
    model.extract(model_args)
    pipeline = pipeline.extract(model_args)
    splat = GaussianModel(0)
    splat.load_ply(os.path.join(args.splat_dir, "point_cloud", f"iteration_{args.gauss_iters}", "point_cloud.ply"))

    def tensor(x):
        return torch.tensor(np.asarray(x), dtype=torch.float32, device="cuda")

    def array(x):
        return x.detach().cpu().numpy()

    base = {"xyz": array(splat._xyz), "scaling": array(splat._scaling), "rotation": array(splat._rotation),
            "opacity": array(splat._opacity), "color": np.clip(0.5 + SH_C0 * array(splat._features_dc)[:, 0], 0, None)}
    n = len(base["xyz"])
    scales, opacity = np.exp(base["scaling"]), 1 / (1 + np.exp(-base["opacity"][:, 0]))
    white, black = tensor([1, 1, 1]), tensor([0, 0, 0])

    def build(g):
        # Splat a partire dagli array; il colore si passa al momento del render
        s = GaussianModel(0)
        s._xyz, s._scaling, s._rotation, s._opacity = (tensor(g[k]) for k in ("xyz", "scaling", "rotation", "opacity"))
        return s

    def render_at(s, w2c, color, background):
        cam = Camera(colmap_id=0, R=w2c[:3, :3].T, T=w2c[:3, 3], FoVx=fovx, FoVy=fovy,
                     image=torch.zeros((3, height, width)), gt_alpha_mask=None, image_name="view", uid=0)
        with torch.no_grad():
            im = render(cam, s, pipeline, background, override_color=tensor(color))["render"]
            return array(im.clamp(0, 1).permute(1, 2, 0))

    # -------------------------------------------------------------------------------------------------------------
    # 3. La superficie. La sagoma di una vista e' il render con gaussiane bianche su sfondo nero, sopra 0.5.
    # -------------------------------------------------------------------------------------------------------------
    with np.load(os.path.join(args.splat_dir, "gaussian_stats", "gaussian_stats.npz")) as stats:
        assert np.allclose(stats["xyz"], base["xyz"], atol=1e-4), "gaussian_stats.npz non corrisponde a questo splat"
        n_views = stats["n_views"]
    ones = np.ones((n, 3))
    silhouettes = [render_at(splat, w2c, ones, black)[..., 0] > 0.5 for w2c in train_w2cs]
    low, high = np.percentile(base["xyz"][n_views > 0], [0.1, 99.9], axis=0)
    size = float((high - low).max())                    # lato piu' lungo dell'oggetto
    radius = args.radius * size
    voxel = size / 320
    solid, origin = carve(silhouettes, train_w2cs, focal, low - 0.03 * size, high + 0.03 * size, voxel)
    points, normals = surface_points(solid, origin, voxel)
    print(f"Oggetto: {size:.2f} unita'. Superficie: {len(points)} punti, uno ogni {voxel:.4f} unita'")

    # -------------------------------------------------------------------------------------------------------------
    # 4. Il punto e la macchia. Si provano punti a caso finche' uno va bene: superficie piatta, materiale davvero
    #    presente appena sotto, macchia abbastanza grande in almeno args.views viste escluse.
    # -------------------------------------------------------------------------------------------------------------
    rotations = quaternions_to_matrices(base["rotation"])
    if args.color is not None:
        color = np.array(args.color)
    else:                                               # colore a caso, ma ben diverso da quello dell'oggetto
        weight = opacity * (n_views >= args.min_views)
        object_color = np.minimum((base["color"] * weight[:, None]).sum(0) / weight.sum(), 1)
        color = rng.uniform(0, 1, 3)
        while np.linalg.norm(color - object_color) < 0.35:
            color = rng.uniform(0, 1, 3)

    for attempt in range(200):
        i = int(rng.integers(len(points)))
        center, normal = points[i], normals[i]
        if flatness(points, normals, i, radius) < 0.9:
            continue
        if splat_density((center - 2 * voxel * normal)[None], base["xyz"], scales, rotations, opacity)[0] < 0.3:
            continue
        # recupera i punti che comporranno la macchia
        chosen = blob_points(points, normals, center, normal, radius, rng)

        # Metodo 1: Strato aggiunto.
        # Una gaussiana piatta per punto, larga quanto basta a coprire i vuoti tra un punto e l'altro
        # e sollevata di un 'voxel', per stare davanti alla superficie dello splat.
        m = len(chosen)
        layer = {"xyz": points[chosen] + voxel * normals[chosen],
                 "scaling": np.log(np.tile([0.7 * voxel, 0.7 * voxel, 0.1 * voxel], (m, 1))),
                 "rotation": quaternions_from_normals(normals[chosen]),
                 "opacity": np.full((m, 1), math.log(0.9 / 0.1))}      # opacita' 0.9
        added = build({k: np.concatenate([base[k], layer[k]]) for k in layer})
        is_stain = np.repeat([[0.0], [1.0]], [n, m], axis=0) * np.ones((1, 3))

        soft = {}                                       # vista -> parte di ogni pixel che viene dalla macchia
        for name, w2c in heldout.items():
            cam_dir = np.linalg.inv(w2c)[:3, 3] - center
            u, v = project(center[None], w2c, focal, width, height)
            if cam_dir @ normal > 0 and 0 <= u[0] < width and 0 <= v[0] < height:      # la camera sta davanti
                soft[name] = render_at(added, w2c, is_stain, black)[..., 0]
        area = {name: int((s > 0.5).sum()) for name, s in soft.items()}
        views = sorted((v for v in area if area[v] >= args.min_mask_px), key=lambda v: -area[v])[:args.views]
        if len(views) == args.views:
            break
    else:
        raise RuntimeError("Nessun punto adatto trovato: provare un raggio piu' piccolo o un altro seed")
    print(f"Macchia nel punto {center.round(3).tolist()} (tentativo {attempt + 1}): {m} gaussiane aggiunte, "
          f"colore {color.round(2).tolist()}")

    # Metodo 2: Ricolorare le Gaussiane.
    # Le Gaussiane da ricolorare devono avere il centro entro il raggio della macchia,
    # e devono essere visibili in almeno 'min_views'.
    recolored = (np.linalg.norm(base["xyz"] - center, axis=1) < radius) & (n_views >= args.min_views)
    print(f"Metodo recolor: {recolored.sum()} gaussiane ricolorate")

    # -------------------------------------------------------------------------------------------------------------
    # 5. Trasferimento sulle foto e salvataggio.
    # -------------------------------------------------------------------------------------------------------------
    methods = {
        "layer": (added, np.concatenate([base["color"], np.tile(color, (m, 1))]), is_stain),
        "recolor": (splat, np.where(recolored[:, None], color, base["color"]), recolored[:, None] * ones),
    }
    rows, mask_px = [], {k: {} for k in methods}
    for name in views:
        P, w2c = photo(name), heldout[name]
        ref = load(os.path.join(poses_dir, name + "_ref.png"))
        Image.fromarray((ref * 255).round().astype(np.uint8)).save(os.path.join(args.out, name + "_ref.png"))
        original = render_at(splat, w2c, base["color"], white)      # A nel commento in cima al file
        for method, (s, colors, defect) in methods.items():
            part = render_at(s, w2c, defect, black)[..., 0]
            edited = render_at(s, w2c, colors, white)               # B
            touched = part[..., None] > 1 / 255         # altrove l'immagine resta esattamente la foto
            image = np.where(touched, np.clip(P + edited - original, 0, 1), P)
            mask = part > 0.5
            mask_px[method][name] = int(mask.sum())
            folder = os.path.join(args.out, method)
            os.makedirs(folder, exist_ok=True)
            Image.fromarray((image * 255).round().astype(np.uint8)).save(os.path.join(folder, name + "_image.png"))
            Image.fromarray(mask.astype(np.uint8) * 255).save(os.path.join(folder, name + "_mask.png"))
            rows.append((f"{name}\n{method}", P, image, mask, ref))
    save_figure(rows, os.path.join(args.out, "prototype.png"))

    with open(os.path.join(args.out, "stain.json"), "w") as f:
        json.dump({"classname": args.c, "defect": "stain", "seed": args.seed, "center": center.tolist(),
                   "normal": normal.tolist(), "radius": radius, "color": color.tolist(), "views": views,
                   "n_added": m, "n_recolored": int(recolored.sum()), "mask_px": mask_px}, f, indent=2)
    print("Pixel della macchia:", json.dumps(mask_px))
    print("Risultati in", args.out)


if __name__ == "__main__":
    main()

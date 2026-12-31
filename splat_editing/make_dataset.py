# Parte 2, passo 4: il dataset sintetico di una classe.
#
# COSA FA
# Crea tanti difetti diversi per ogni tipo (Stains, Missing, Burrs) e mette ognuno su piu' foto vere. Le foto sono le
# viste escluse dallo splat con posa riuscita al passo 1: lo splat non le ha mai viste, come le immagini di test.
#
# METODI, scelti con i prototipi del passo 3
#   Stains    "layer"  (make_stain.py)     strato di gaussiane piccole appoggiato sulla superficie
#   Missing   "closed" (make_missing.py)   taglio netto, con il buco richiuso
#   Burrs     "solid"  (make_burr.py)      punta irregolare riempita di gaussiane piccole
#
# COME NASCE UN DIFETTO
#   1. Si propone un difetto a caso: dove sta, quanto e' grande, che forma ha e, per le macchie, di che colore e'.
#   2. Si scorrono le foto in ordine casuale e si tengono le prime "views" che passano quattro controlli:
#        - il difetto si vede: la maschera ha almeno MIN_MASK_PX pixel;
#        - il difetto si nota: almeno MIN_CHANGED dei pixel della maschera cambia in modo visibile;
#        - la maschera lo copre: a piu' di 2 pixel dal suo bordo la foto non cambia quasi (al massimo MAX_OUTSIDE).
#          Scarta i difetti rimasti semitrasparenti, che si vedono anche dove la maschera non arriva;
#        - non restano pezzetti sospesi: al massimo MAX_FLOATING pixel staccati dall'oggetto, oltre a quelli della foto.
#   3. Se le foto adatte non bastano, si scarta il difetto e se ne propone un altro.
# Le dimensioni sono estratte dagli intervalli di SIZES. Sono scelte nostre: non vengono dalle maschere di test, che non
# si possono usare per costruire i dati di training.
#
# SE COLAB SI DISCONNETTE
# Ogni difetto viene salvato appena e' pronto. Rilanciando lo stesso comando si riparte da quelli che mancano, e il
# risultato e' lo stesso: il caso di ogni difetto dipende solo da seed, tipo e numero del difetto.
#
# USO (dalla cartella del repo)
#   python splat_editing/make_dataset.py -c <nome_classe> -splat_dir <cartella dello splat> -out <cartella di uscita>
#
# FILE PRODOTTI, con le stesse cartelle di MAD (<tipo> = Stains, Missing, Burrs)
#   test/<tipo>/<difetto>_<foto>.png          foto con il difetto, es. test/Burrs/007_train_095.png
#   ground_truth/<tipo>/<difetto>_<foto>.png  la sua maschera, con lo stesso nome (bianco = difetto)
#   test/good/<foto>.png                      le foto senza difetti
#   reference/<foto>.png                      render dell'oggetto sano alla posa stimata: uno per foto, vale per tutte
#                                             le immagini nate da quella foto
#   defects/<tipo>_<difetto>.json             com'e' fatto ogni difetto
#   images.csv                                una riga per immagine: file, tipo, difetto, foto e misure sulla maschera.
#                                             Scritto per ultimo: se c'e', il dataset e' completo
#   settings.json                             impostazioni usate
import os
import sys
import csv
import json
import time
import argparse

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)   # per importare i moduli del repo anche lanciando lo script da questa cartella

from splat_editing.make_burr import add_to_photo, burr_colors, choose_point, spike
from splat_editing.make_missing import choose_piece, cut_closed, remove_from_photo, weighted_median
from splat_editing.make_stain import blob_points, flatness, quaternions_from_normals, quaternions_to_matrices
from splat_editing.scene import add_scene_arguments, load_scene, save_image
from splat_editing.surface import splat_density, surface_points

# Dimensioni dei difetti, come parte del lato piu' lungo dell'oggetto: ogni difetto ne prende una a caso nell'intervallo
SIZES = {
    "Stains": {"radius": (0.02, 0.06)},                           # raggio della macchia
    "Missing": {"max_extent": (0.10, 0.25)},                      # lunghezza massima del pezzo
    "Burrs": {"radius": (0.015, 0.03), "height": (0.03, 0.08)},   # raggio della base e lunghezza
}
MIN_MASK_PX = {"Stains": 150, "Missing": 300, "Burrs": 100}       # pixel minimi del difetto per usare una foto
MIN_CHANGED = 0.5       # parte minima della maschera in cui la foto deve cambiare in modo visibile
MAX_OUTSIDE = 0.1       # pixel cambiati lontano dalla maschera, come parte dei pixel della maschera
MAX_FLOATING = 5        # pixel staccati dall'oggetto che il difetto puo' aggiungere alla foto
VISIBLE = 10 / 255      # differenza da cui un pixel si considera cambiato
MAX_ATTEMPTS = 3000     # proposte per ogni difetto, prima di arrendersi


def prepare(scene):
    # Aggiunge alla scena cio' che serve a creare i difetti e che non cambia da un difetto all'altro
    scene.points, scene.normals = surface_points(scene.solid, scene.origin, scene.voxel)
    scene.rotations = quaternions_to_matrices(scene.gaussians["rotation"])
    scene.depth_inside = ndimage.distance_transform_edt(scene.solid)          # distanza dalla superficie, in voxel
    scene.visible = np.where(scene.n_views >= 10)[0]                          # gaussiane che si vedono bene
    # Orientamento delle gaussiane visibili: quello della superficie nel punto piu' vicino a ognuna
    _, nearest = cKDTree(scene.points).query(scene.gaussians["xyz"][scene.visible])
    scene.orientation = scene.normals[nearest]


# ---------------------------------------------------------------------------------------------------------------------
# I TRE TIPI DI DIFETTO
# Ogni funzione propone un difetto a caso e restituisce:
#   put      funzione che lo mette su una foto: put(w2c, photo) -> foto con il difetto, maschera
#   info     com'e' fatto il difetto, da salvare nel suo .json
# oppure None, se il punto o il pezzo provato non va bene. size contiene le dimensioni estratte da SIZES.
# ---------------------------------------------------------------------------------------------------------------------
def propose_stain(scene, rng, size):
    g, voxel = scene.gaussians, scene.voxel
    radius = size["radius"] * scene.size

    # 1. Il punto: la superficie deve essere piatta, e sotto deve esserci davvero materiale
    i = int(rng.integers(len(scene.points)))
    center, normal = scene.points[i], scene.normals[i]
    if flatness(scene.points, scene.normals, i, radius) < 0.9:
        return None
    below = (center - 2 * voxel * normal)[None]
    if splat_density(below, g["xyz"], g["scales"], scene.rotations, g["opacity"])[0] < 0.3:
        return None

    # 2. Il colore viene scelto a caso, ma deve essere ben diverso da quello dell'oggetto in quel punto (mediana delle 500 gaussiane visibili
    #    piu' vicine)
    order = np.argsort(np.linalg.norm(g["xyz"][scene.visible] - center, axis=1))[:500]
    near = scene.visible[order]
    material = np.array([weighted_median(g["color"][None, near, c], scene.contrib[None, near])[0] for c in range(3)])
    color = rng.uniform(0, 1, 3)
    while np.linalg.norm(color - material) < 0.35:
        color = rng.uniform(0, 1, 3)

    # 3. Lo strato: una gaussiana piatta per ogni punto della macchia, sollevata di un voxel
    chosen = blob_points(scene.points, scene.normals, center, normal, radius, rng)
    m, n = len(chosen), len(g["xyz"])
    if m < 10:
        return None
    layer = {"xyz": scene.points[chosen] + voxel * scene.normals[chosen],
             "scales": np.tile([0.7 * voxel, 0.7 * voxel, 0.1 * voxel], (m, 1)),
             "rotation": quaternions_from_normals(scene.normals[chosen]), "opacity": np.full(m, 0.9),
             "color": np.tile(color, (m, 1))}
    added = {k: np.concatenate([g[k], layer[k]]) for k in layer}
    is_stain = (np.arange(n + m) >= n)[:, None] * np.ones((1, 3))

    def put(w2c, photo):
        # foto + (B - A): la macchia si aggiunge alla foto, che conserva la sua grana (vedi make_stain.py)
        part = scene.render_at(added, w2c, is_stain, 0)[..., :1]
        A = scene.render_at(g, w2c, g["color"], 1)
        B = scene.render_at(added, w2c, added["color"], 1)
        return np.where(part > 1 / 255, np.clip(photo + B - A, 0, 1), photo), part[..., 0] > 0.5

    return put, {"center": center, "normal": normal, "color": color}


def propose_missing(scene, rng, size):
    found = choose_piece(scene, scene.points, rng, size["max_extent"])
    if found is None:
        return None
    piece, plane, d = found
    g = dict(scene.gaussians, n_views=scene.n_views)
    before, removed, after, _, _ = cut_closed(scene, g, piece, plane, d, scene.depth_inside)
    extent = (np.ptp(np.argwhere(piece), axis=0) + 1) * scene.voxel / scene.size

    def put(w2c, photo):
        return remove_from_photo(scene, w2c, photo, before, removed, after)

    return put, {"plane_point": plane, "plane_normal": d, "extent": extent}


def propose_burr(scene, rng, size):
    g = scene.gaussians
    radius, height = size["radius"] * scene.size, size["height"] * scene.size
    found = choose_point(scene, scene.points, scene.normals, scene.rotations, rng, radius, height)
    if found is None:
        return None
    center, normal, direction = found
    shape = spike(scene, scene.points, scene.normals, center, normal, direction, radius, height, rng)
    if shape is None:
        return None
    xyz, facing = shape
    m, n = len(xyz), len(g["xyz"])
    _, shaded = burr_colors(scene, scene.visible, scene.orientation, center, facing)
    burr = {"xyz": xyz, "scales": np.full((m, 3), 0.7 * scene.voxel), "opacity": np.full(m, 0.95), "color": shaded,
            "rotation": np.tile([1.0, 0.0, 0.0, 0.0], (m, 1))}
    added = {k: np.concatenate([g[k], burr[k]]) for k in burr}

    def put(w2c, photo):
        return add_to_photo(scene, w2c, photo, added, n)

    return put, {"center": center, "normal": normal, "direction": direction}


PROPOSE = {"Stains": propose_stain, "Missing": propose_missing, "Burrs": propose_burr}


def floating(image):
    # Pixel staccati dall'oggetto, su sfondo bianco. La sagoma di un oggetto intero e' una sola, da qualsiasi parte lo si
    # guardi: cio' che sta fuori dalla parte piu' grande e' un resto lasciato dalla modifica.
    labels, n = ndimage.label(image.min(axis=2) < 0.9, np.ones((3, 3)))
    count = np.bincount(labels.ravel())[1:]
    return int(count.sum() - count.max()) if n else 0


def make_defect(scene, defect, number, seed, views):
    # Un difetto e le foto su cui si vede. Restituisce le immagini (foto -> immagine, maschera) e le informazioni.
    rng = np.random.default_rng([seed, list(PROPOSE).index(defect), number])
    for attempt in range(MAX_ATTEMPTS):
        size = {k: float(rng.uniform(*limits)) for k, limits in SIZES[defect].items()}
        found = PROPOSE[defect](scene, rng, size)
        if found is None:
            continue
        put, info = found
        images, measures = {}, {}
        names = rng.permutation(list(scene.heldout))
        for tried, name in enumerate(names):
            if len(images) + len(names) - tried < views:                      # le foto rimaste non bastano piu'
                break
            photo = scene.photo(name)
            image, mask = put(scene.heldout[name], photo)
            if mask.sum() < MIN_MASK_PX[defect]:
                continue
            changed = np.abs(image - photo).max(axis=2) > VISIBLE
            if changed[mask].mean() < MIN_CHANGED:
                continue
            if (changed & ~ndimage.binary_dilation(mask, iterations=2)).sum() > MAX_OUTSIDE * mask.sum():
                continue
            if floating(image) - floating(photo) > MAX_FLOATING:
                continue
            images[str(name)] = image, mask
            measures[str(name)] = {"mask_px": int(mask.sum()),
                                   "mask_changed_%": round(100 * float(changed[mask].mean()), 1),
                                   "changed_outside_%": round(100 * float((changed & ~mask).sum()
                                                                            / changed.sum()), 1)}
            if len(images) == views:
                info = {k: np.asarray(v).round(4).tolist() for k, v in info.items()}
                return images, {"defect": defect, "number": number, "attempts": attempt + 1, "size": size, **info,
                                "photos": measures}
    raise RuntimeError(f"{defect} {number}: nessun difetto adatto in {MAX_ATTEMPTS} tentativi")


def write_json(data, path):
    # Prima in un file provvisorio: se la sessione cade a meta', non resta un .json incompleto
    with open(path + ".tmp", "w") as f:
        json.dump(data, f, indent=2)
    os.replace(path + ".tmp", path)


def main():
    parser = argparse.ArgumentParser(description="Dataset sintetico di una classe")
    add_scene_arguments(parser)
    parser.add_argument("-per_type", type=int, default=50, help="difetti per ogni tipo")
    parser.add_argument("-views", type=int, default=5, help="foto su cui mettere ogni difetto")
    parser.add_argument("-seed", type=int, default=0, help="cambiandolo si ottiene un altro dataset")
    args = parser.parse_args()

    # -----------------------------------------------------------------------------------------------------------------
    # 1. Le impostazioni. Se la cartella contiene gia' un dataset, deve essere stato iniziato con le stesse: altrimenti
    #    ne uscirebbe uno misto.
    # -----------------------------------------------------------------------------------------------------------------
    settings = {"classname": args.c, "seed": args.seed, "per_type": args.per_type, "views": args.views,
                "sizes": {k: {n: list(v) for n, v in s.items()} for k, s in SIZES.items()}, "min_mask_px": MIN_MASK_PX,
                "min_changed": MIN_CHANGED, "max_outside": MAX_OUTSIDE, "max_floating": MAX_FLOATING}
    os.makedirs(os.path.join(args.out, "defects"), exist_ok=True)
    settings_path = os.path.join(args.out, "settings.json")
    if os.path.exists(settings_path):
        with open(settings_path) as f:
            if json.load(f) != settings:
                raise RuntimeError(f"{args.out} contiene un dataset con altre impostazioni: usare un'altra cartella")
    write_json(settings, settings_path)

    scene = load_scene(args)
    prepare(scene)

    # -----------------------------------------------------------------------------------------------------------------
    # 2. Le foto senza difetti e i reference.
    # -----------------------------------------------------------------------------------------------------------------
    for folder in ["reference", "test/good"] + [f"{a}/{b}" for a in ("test", "ground_truth") for b in PROPOSE]:
        os.makedirs(os.path.join(args.out, folder), exist_ok=True)
    for name in scene.heldout:
        save_image(scene.photo(name), os.path.join(args.out, "test/good", name + ".png"))
        save_image(scene.reference(name), os.path.join(args.out, "reference", name + ".png"))

    # -----------------------------------------------------------------------------------------------------------------
    # 3. I difetti. Il .json si scrive dopo le immagini: se c'e', quel difetto e' completo e non si rifa'.
    # -----------------------------------------------------------------------------------------------------------------
    start = time.time()
    for number in range(args.per_type):
        for defect in PROPOSE:                          # un difetto per tipo a ogni giro
            path = os.path.join(args.out, "defects", f"{defect}_{number:03d}.json")
            if os.path.exists(path):
                continue
            images, info = make_defect(scene, defect, number, args.seed, args.views)
            for name, (image, mask) in images.items():
                file = f"{defect}/{number:03d}_{name}.png"
                save_image(image, os.path.join(args.out, "test", file))
                save_image(mask.astype(np.float32), os.path.join(args.out, "ground_truth", file))
            write_json(info, path)
            print(f"[{time.time() - start:6.0f} s] {defect} {number:03d}: tentativi {info['attempts']}, pixel della "
                  f"maschera {[m['mask_px'] for m in info['photos'].values()]}", flush=True)

    # -----------------------------------------------------------------------------------------------------------------
    # 4. L'elenco delle immagini. Le foto senza difetti hanno la maschera vuota, quindi nessun file nella colonna mask.
    # -----------------------------------------------------------------------------------------------------------------
    columns = ["image", "mask", "reference", "defect", "number", "photo", "mask_px", "mask_changed_%",
               "changed_outside_%"]
    rows = [{"image": f"test/good/{name}.png", "reference": f"reference/{name}.png", "defect": "good", "photo": name,
             "mask_px": 0} for name in scene.heldout]
    for defect in PROPOSE:
        for number in range(args.per_type):
            with open(os.path.join(args.out, "defects", f"{defect}_{number:03d}.json")) as f:
                photos = json.load(f)["photos"]
            for name, measures in photos.items():
                file = f"{defect}/{number:03d}_{name}.png"
                rows.append({"image": f"test/{file}", "mask": f"ground_truth/{file}", "defect": defect,
                             "reference": f"reference/{name}.png", "number": number, "photo": name, **measures})
    csv_path = os.path.join(args.out, "images.csv")
    with open(csv_path + ".tmp", "w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(csv_path + ".tmp", csv_path)
    print(f"Dataset completo: {len(rows)} immagini in {args.out}")


if __name__ == "__main__":
    main()

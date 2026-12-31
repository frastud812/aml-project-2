# Parte 2, passo 3: prototipo del difetto "missing" (pezzo mancante).
#
# COSA FA
#   1. Sceglie un pezzo sporgente dell'oggetto e lo separa dal resto con un piano di taglio.
#   2. Toglie il pezzo dallo splat in due modi, per confrontarli:
#       - "open": toglie solo le gaussiane con il centro nel pezzo rimosso e basta (il metodo "standard" della traccia);
#       - "closed": rimuove anche le gaussiane grandi a cavallo del piano, e chiude il "buco".
#   3. Per alcune viste escluse in cui il pezzo si vedeva, lo toglie dalla foto vera e calcola la maschera.
#
# PERCHE' IL METODO "closed"
# Lo splat e' cavo perciò descrive solo la superficie.
# Quando un pezzo viene tolto, si apre un "buco" che mostra l'interno dell'oggetto.
# Poichè nessuna foto lo ha mai mostrato, l'interno risulta molto "disordinato" (nessun passo di raffinamento eseguito in quel punto).
# Le gaussiane grandi che ricadano a cavallo del piano di taglio hanno un ulteriore problema:
# - si può decidere di farla rimanere intera, ma in quel caso sporgerebbe oltre il taglio, (metodo "open")
# - si può far sparire interamente, ma ciò procurerebbe una rimozione di una parte anche al di fuori del taglio (parte "sana").
# Percio':
#   - ogni gaussiana grande vicina al taglio viene sostituita da tante gaussiane piccole che insieme le somigliano
#     (split), e si tolgono solo quelle oltre il piano;
#   - per risolvere il problema della cavità interna: sotto il taglio, per una profondita' di pochi voxel, si tolgono le gaussiane interne, che prima erano nascoste,
#   e si riempie lo spazio con gaussiane piccole, con i colori delle gaussiane visibili piu' vicine. E' come se il buco venisse rattoppato, dando l'impressione
#   di un oggetto "pieno". (metodo "closed")
#
# COME SI TOGLIE IL PEZZO DALLA FOTO
# Dalla stessa posa della foto si fanno due render:
#        M = quanta parte di ogni pixel veniva dal pezzo tolto (1 = tutto, 0 = niente): e' il render dello splat
#            PRIMA del taglio, con le gaussiane del pezzo bianche e tutte le altre nere
#        B = lo splat DOPO il taglio
# e si sostituisce la foto solo dove c'era il pezzo:
#        foto senza il pezzo = M * B + (1 - M) * foto
# Per lo stain si usava foto + (B - A), che conserva la grana della foto sotto la macchia. Qui no: la grana del pezzo
# deve sparire con il pezzo, altrimenti ne resterebbe un'ombra sullo sfondo bianco.
#
# MASCHERA
# I pixel con M sopra 0.5, cioe' quelli in cui prima si vedeva il pezzo.
#
# USO (dalla cartella del repo)
#   python splat_editing/make_missing.py -c <nome_classe> -splat_dir <cartella dello splat> -out <cartella di uscita>
#
# FILE PRODOTTI, per ogni metodo (cartelle open/ e closed/)
#   train_XXX_image.png   foto senza il pezzo
#   train_XXX_mask.png    maschera (bianco = difetto)
# e nella cartella principale
#   train_XXX_ref.png     reference del passo 1, lo stesso per i due metodi
#   prototype.png         figura di confronto
#   missing.json          piano, dimensioni del pezzo, viste e pixel; scritto per ultimo
import os
import sys
import json
import argparse

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)   # per importare i moduli del repo anche lanciando lo script da questa cartella

from splat_editing.make_stain import quaternions_from_normals, quaternions_to_matrices
from splat_editing.scene import add_scene_arguments, load_scene, save_image
from splat_editing.surface import surface_points


def choose_piece(scene, points, rng, max_extent):
    # Prova un taglio a caso: un punto della superficie, una direzione d che va verso l'esterno dell'oggetto e una
    # profondita'. Il pezzo e' la parte di oggetto oltre il piano collegata a quel punto. Restituisce None se il pezzo
    # e' troppo grande o troppo piccolo in modo tale che restino solo punte, spigoli e sporgenze.
    tip = points[rng.integers(len(points))]
    d = (tip - points.mean(axis=0)) / scene.size + rng.normal(0, 0.3, 3)
    d /= np.linalg.norm(d)
    plane = tip - rng.uniform(0.04, 0.10) * scene.size * d              # un punto del piano di taglio
    axes = [scene.origin[a] + (np.arange(scene.solid.shape[a]) + 0.5) * scene.voxel for a in range(3)]
    height = (axes[0][:, None, None] - plane[0]) * d[0] + (axes[1][None, :, None] - plane[1]) * d[1] \
        + (axes[2][None, None, :] - plane[2]) * d[2]                    # distanza dal piano di ogni voxel
    labels, _ = ndimage.label(scene.solid & (height > 0))
    i = np.clip(((tip - scene.origin) / scene.voxel).astype(int), 1, np.array(scene.solid.shape) - 2)
    near = labels[i[0] - 1:i[0] + 2, i[1] - 1:i[1] + 2, i[2] - 1:i[2] + 2]
    if not near.any():
        return None
    piece = labels == near[near > 0][0]
    idx = np.argwhere(piece)
    extent = (np.ptp(idx, axis=0) + 1) * scene.voxel
    if extent.max() > max_extent * scene.size or np.median(extent) < 0.03 * scene.size:
        return None
    return piece, plane, d


def split(g, chosen, target):
    # Sostituisce ogni gaussiana scelta con una griglia di gaussiane piccole, distanti "target" lungo i suoi assi. Le
    # opacita' sono calcolate in modo tale che, sovrapposte, le piccole coprano circa quanto la grande.
    parts = {k: [v[~chosen]] for k, v in g.items()}
    rotations = quaternions_to_matrices(g["rotation"][chosen])
    for i, R in zip(np.where(chosen)[0], rotations):
        s = g["scales"][i]
        steps = [np.arange(-np.ceil(3 * a / target), np.ceil(3 * a / target) + 1) * target if a > target
                 else np.zeros(1) for a in s]                            # posizioni lungo i tre assi
        offset = np.stack(np.meshgrid(*steps, indexing="ij"), axis=-1).reshape(-1, 3)
        profile = g["opacity"][i] * np.exp(-0.5 * ((offset / s) ** 2).sum(axis=1))      # opacita' della grande li'
        n_split = int((s > target).sum())
        thickness = -np.log(1 - np.minimum(profile, 0.999)) / np.sqrt(2 * np.pi) ** n_split
        keep = profile > 0.004                                           # sotto 1/255 il renderer le ignora
        m = int(keep.sum())
        parts["xyz"].append(g["xyz"][i] + offset[keep] @ R.T)
        parts["scales"].append(np.tile(np.minimum(s, target), (m, 1)))
        parts["rotation"].append(np.tile(g["rotation"][i], (m, 1)))
        parts["opacity"].append(1 - np.exp(-thickness[keep]))
        parts["color"].append(np.tile(g["color"][i], (m, 1)))
        parts["n_views"].append(np.full(m, g["n_views"][i]))
    return {k: np.concatenate(v) for k, v in parts.items()}


#
# Metodo che determina quali gaussiane hanno il centro nel pezzo da togliere.
# Restituisce un vero/falso per gaussiana, nello stesso ordine di "xyz".
#   xyz        centri delle gaussiane
#   region     griglia di cubetti (voxel): vero = cubetto del pezzo da rimuovere
#   plane, d   un punto del piano di taglio e la direzione che va dal piano verso il pezzo
# Una gaussiana e' nel pezzo se valgono entrambe le condizioni:
#   - si trova oltre il piano.
#   - il suo "cubetto" fa parte di region.
# La funzione tiene conto solo della posizione del centro della gaussiana, non della sua grandezza (se si estende anche nella
# regione al di fuori del pezzo da rimuovere), per questo nella strategia "open", il bordo rimane "sfrangiato".
def in_piece(xyz, scene, region, plane, d):
    #  i = cubetto in cui cade ogni centro.
    i = np.floor((xyz - scene.origin) / scene.voxel).astype(int)
    # Dentro la griglia, e oltre il piano: (xyz - plane) @ d e' la distanza dal piano, positiva dalla parte del pezzo
    to_be_removed = ((i >= 0) & (i < region.shape)).all(axis=1) & ((xyz - plane) @ d > 0)
    # Tra quelle rimaste, solo quelle il cui cubetto e' del pezzo
    to_be_removed[to_be_removed] = region[tuple(i[to_be_removed].T)]
    return to_be_removed


def weighted_median(values, weights):
    # Mediana pesata di ogni riga: il valore a cui si arriva sommando meta' dei pesi, in ordine crescente di valore
    order = np.argsort(values, axis=1)
    total = np.cumsum(np.take_along_axis(weights, order, axis=1), axis=1)
    middle = (total >= total[:, -1:] / 2).argmax(axis=1)
    return np.take_along_axis(values, order, axis=1)[np.arange(len(values)), middle]


# Crea il materiale che chiude il buco lasciato dal pezzo: gaussiane nuove, piccole e quasi opache, messe subito sotto il
# taglio. Serve perche' lo splat e' cavo: senza, dal taglio si vedrebbe l'interno.
#   scene          splat, griglia di cubetti (voxel) e misure del passo 2
#   piece          griglia di vero/falso: i cubetti del pezzo tolto
#   plane, d       un punto del piano di taglio e la direzione che va dal piano verso il pezzo
#   kept_visible   vero/falso per gaussiana: quelle rimaste e ben visibili, da cui si prendono i colori
#   depth          spessore del riempimento, in cubetti
# Restituisce:
#   fill           tabella delle gaussiane nuove, con le stesse colonne dello splat
#   filled         griglia di vero/falso: i cubetti riempiti
def fill_cut(scene, piece, plane, d, kept_visible, depth):
    g = scene.gaussians

    # 1. Quali cubetti riempire: quelli pieni dell'oggetto rimasto, fino a depth cubetti dal pezzo. binary_dilation
    #    allarga il pezzo di un cubetto alla volta: cio' che tocca e' il materiale accanto al taglio.
    #    Si tiene solo il corpo dell'oggetto: tra parti vicine (es. due zampe) la forma ricavata dalle sagome ha dei
    #    cubetti staccati che nell'oggetto non esistono, e riempiendoli resterebbero dei puntini sospesi nel vuoto.
    labels, _ = ndimage.label(scene.solid & ~piece)
    count = np.bincount(labels.ravel())                                  # cubetti di ogni parte
    count[0] = 0                                                         # la "parte" 0 e' il vuoto
    kept = (count >= 0.01 * count.sum())[labels]
    contact = ndimage.binary_dilation(piece) & kept                      # a contatto con il pezzo: la faccia del taglio
    filled = ndimage.binary_dilation(piece, iterations=depth) & kept     # la faccia e il materiale sotto

    # 2. Dove mettere le gaussiane: una al centro di ogni cubetto. Quelle della faccia vengono spostate esattamente sul
    #    piano, altrimenti la faccia sarebbe a gradini.
    front = scene.origin + (np.argwhere(contact) + 0.5) * scene.voxel
    front = front - ((front - plane) @ d)[:, None] * d
    inside = scene.origin + (np.argwhere(filled & ~contact) + 0.5) * scene.voxel
    xyz = np.concatenate([front, inside])

    # 3. Di che colore: la mediana delle 500 gaussiane visibili piu' vicine, dove conta di piu' chi contribuisce di piu'
    #    alle immagini (passo 2). La mediana, a differenza della media, ignora le poche gaussiane molto chiare che
    #    lascerebbero delle chiazze. Si calcola separatamente per rosso, verde e blu.
    _, near = cKDTree(g["xyz"][kept_visible]).query(xyz, k=500)
    color = np.stack([weighted_median(g["color"][kept_visible][:, c][near], scene.contrib[kept_visible][near])
                      for c in range(3)], axis=1)

    # 4. Che forma: larghe 0.7 cubetti, cosi' le vicine si sovrappongono e non restano buchi. Quelle della faccia sono
    #    sottili (0.1) e parallele al piano, le altre sono tonde (0.7).
    thickness = np.where(np.arange(len(xyz)) < len(front), 0.1, 0.7)[:, None]
    m = len(xyz)
    fill = {"xyz": xyz, "scales": np.concatenate([np.full((m, 2), 0.7), thickness], axis=1) * scene.voxel,
            "rotation": quaternions_from_normals(np.tile(d, (m, 1))), "opacity": np.full(m, 0.95), "color": color,
            "n_views": np.zeros(m, dtype=int)}
    return fill, filled


# Toglie il pezzo dallo splat con il metodo "closed". La usano sia questo prototipo sia make_dataset.py.
#   g              gaussiane dello splat, con anche n_views (passo 2)
#   piece          griglia di vero/falso: i cubetti del pezzo da togliere
#   plane, d       un punto del piano di taglio e la direzione che va dal piano verso il pezzo
#   depth_inside   distanza di ogni cubetto dalla superficie dell'oggetto, in cubetti
#   depth          spessore del materiale che chiude il taglio, in cubetti
# Restituisce le tre tabelle che servono a remove_from_photo (before, removed, after), quante gaussiane sono state
# divise e quante aggiunte.
def cut_closed(scene, g, piece, plane, d, depth_inside, depth=5):
    region = ndimage.binary_dilation(piece, iterations=3)
    removed_open = in_piece(g["xyz"], scene, region, plane, d)
    # Metodo "closed":
    #   1. si trovano le gaussiane grandi vicine al taglio (near);
    #   2. ognuna viene sostituita da tante gaussiane piccole che insieme le somigliano (split);
    #   3. si trovano le gaussiane con il centro nel pezzo (in_piece); dopo la modifica al punto 2, le gaussiane
    #   ora sono piccole, quindi il taglio appare netto.
    #   4. si crea il materiale che chiude il buco, con i colori delle gaussiane visibili vicine (fill_cut);
    #   5. si trovano le gaussiane interne appena sotto il taglio (hidden): prima erano coperte, ora si vedrebbero;
    #   6. splat dopo il taglio (after) = gaussiane del punto 2, meno quelle dei punti 3 e 5, piu' quelle del punto 4.
    # ---------------------------------------------------------------------------------------------------------

    # 1. Gaussiane grandi da dividere: quelle che arrivano (3 deviazioni standard) fino alla zona del taglio, cioe' al
    # pezzo o al materiale subito sotto.
    largest = g["scales"].max(axis=1)
    near = largest > 2 * scene.voxel
    piece_xyz = scene.origin + (np.argwhere(piece) + 0.5) * scene.voxel
    dist, _ = cKDTree(piece_xyz).query(g["xyz"][near])
    near[near] = dist < 3 * largest[near] + depth * scene.voxel
    # 2. Divisione in gaussiane piccole
    before = split(g, near, 2 * scene.voxel)
    # 3. Gaussiane del pezzo, da togliere
    removed = in_piece(before["xyz"], scene, region, plane, d)
    # 4. Materiale che chiude il buco. I colori si prendono dalle gaussiane rimaste che si vedono in almeno 10 viste
    kept_visible = (scene.n_views >= 10) & ~removed_open
    fill, filled = fill_cut(scene, piece, plane, d, kept_visible, depth)
    # 5. Gaussiane interne, da togliere. Dentro l'oggetto ci sono gaussiane che nessuna foto ha mai mostrato:
    # finche' erano coperte non creavano problemi, ma ora spunterebbero dalla faccia del taglio.
    #    Una gaussiana si toglie se sta nella zona del taglio (a) e prima era nascosta (b oppure c):
    #      a. il suo cubetto è riempito (filled, passo 4) oppure del pezzo (piece, scelto da choose_piece).
    #         "filled" e "piece" sono etichette dei cubetti: un cubetto attraversato dal piano ne ha una sola,
    #         decisa dal suo centro ("piece" se il centro è oltre il piano), anche se una sua porzione sta
    #         dall'altra parte. Una gaussiana in un cubetto "piece", ma nella porzione da tenere, non viene tolta
    #         al passo 3 (funzione in_piece, perché essa guarda alla posizione nel piano).
    #         Se a questo punto si controllassero solo i cubetti "filled", nessun punto controllerebbe questo tipo di gaussiane,
    #         per questo qui si usa filled | piece.
    #      b. la gaussiana si vedeva in meno di 10 viste di training;
    #      c. la gaussiana si trova a piu' di 2 cubetti dalla superficie dell'oggetto. Serve per le gaussiane divise al punto
    #         2: una gaussiana grande può avere un centro anche molto interno all'oggetto e arrivare in superficie grazie alla propria
    #         estensione; le guassiane più piccole create da essa, ereditano tutte il suo numero di viste (n_views), quindi risulterebbero
    #         visibili anche quelle che si trovano in profondita', quando in realtà sarebbero coperte.
    i = np.floor((before["xyz"] - scene.origin) / scene.voxel).astype(int)      # cubetto di ogni gaussiana
    i = np.clip(i, 0, np.array(filled.shape) - 1)                               # mai fuori dalla griglia
    near_cut = (filled | piece)[tuple(i.T)]                                     # a
    rarely_seen = before["n_views"] < 10                                        # b
    deep = depth_inside[tuple(i.T)] > 2                                         # c
    hidden = near_cut & (rarely_seen | deep)
    # 6. Splat dopo il taglio
    after = {k: np.concatenate([before[k][~removed & ~hidden], fill[k]]) for k in before}
    return before, removed, after, int(near.sum()), len(fill["xyz"])


# Toglie il pezzo da una foto. Restituisce la foto senza il pezzo e la maschera del difetto.
#   scene     serve per il renderer (render_at)
#   w2c       posa vera della foto
#   photo     foto originale
#   before    gaussiane prima del taglio
#   removed   vero/falso per ogni gaussiana di before, indica quali vanno rimosse
#   after     gaussiane dopo il taglio
def remove_from_photo(scene, w2c, photo, before, removed, after):
    # 1. M: dove si vedeva il pezzo. Render prima del taglio, con il pezzo bianco e tutto il resto nero. Ogni pixel dice
    #    quanta parte veniva dal pezzo: 1 = tutto, 0 = niente (il pezzo non c'era, oppure era coperto).
    M = scene.render_at(before, w2c, removed[:, None] * np.ones((1, 3)), 0)[..., 0]

    # 2. B: cosa si vede ora. Render dopo il taglio, con i colori veri e lo sfondo bianco.
    B = scene.render_at(after, w2c, after["color"], 1)

    # 3. covered: dove c'è ancora l'oggetto dopo il taglio (1) e dove si vede lo sfondo (0).
    covered = scene.render_at(after, w2c, np.ones((len(after["xyz"]), 3)), 0)[..., 0]

    weight = np.clip(M, 0, 1)
    weight = np.where(covered < 0.5, np.minimum(2 * ndimage.maximum_filter(weight, size=5), 1), weight)
    weight = np.where(weight > 0.02, weight, 0)[..., None]

    # 4. Foto senza il pezzo: B dove weight vale 1, la foto dove vale 0, un misto sui bordi. La maschera segna i pixel
    #    che per piu' di meta' venivano dal pezzo: usa M, non weight, perche' i ritocchi servono solo all'immagine.
    return weight * B + (1 - weight) * photo, M > 0.5


def save_figure(rows, path):
    # Una riga per vista e metodo: foto, foto senza il pezzo, i due ingrandimenti, maschera, reference
    from matplotlib.figure import Figure
    titles = ["foto originale", "foto senza il pezzo", "ingrandimento: prima", "ingrandimento: dopo", "maschera",
              "reference (passo 1)"]
    fig = Figure(figsize=(18, 3.2 * len(rows)), layout="constrained")
    axs = fig.subplots(len(rows), 6, squeeze=False)
    for r, (label, photo, image, mask, ref) in enumerate(rows):
        ys, xs = np.nonzero(mask)
        size = max(np.ptp(ys), np.ptp(xs), 30) if len(ys) else mask.shape[0] // 2
        cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (mask.shape[0] // 2, mask.shape[1] // 2)
        zoom = np.s_[max(cy - size, 0):cy + size, max(cx - size, 0):cx + size]
        for c, im in enumerate([photo, image, photo[zoom], image[zoom], mask, ref]):
            axs[r, c].imshow(im, **({"cmap": "gray", "vmin": 0, "vmax": 1} if im.ndim == 2 else {}))
            axs[r, c].set_xticks([]), axs[r, c].set_yticks([])
            if r == 0:
                axs[r, c].set_title(titles[c])
        axs[r, 0].set_ylabel(label)
    fig.savefig(path, dpi=70)


def main():
    parser = argparse.ArgumentParser(description="Prototipo del difetto missing")
    add_scene_arguments(parser)
    parser.add_argument("-seed", type=int, default=0, help="decide quale pezzo si toglie e le viste")
    parser.add_argument("-max_extent", type=float, default=0.2, help="lunghezza massima del pezzo / lato dell'oggetto")
    parser.add_argument("-views", type=int, default=4, help="viste escluse da cui togliere il pezzo")
    parser.add_argument("-min_mask_px", type=int, default=300, help="pixel minimi del pezzo per usare una vista")
    parser.add_argument("-min_changed", type=float, default=0.5,
                        help="parte minima della maschera in cui la foto deve cambiare in modo visibile")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    scene = load_scene(args)
    g = dict(scene.gaussians, n_views=scene.n_views)
    points, _ = surface_points(scene.solid, scene.origin, scene.voxel)
    depth_inside = ndimage.distance_transform_edt(scene.solid)           # distanza dalla superficie, in voxel

    for attempt in range(1000):
        # ---------------------------------------------------------------------------------------------------------
        # 1. Il pezzo da togliere.
        # ---------------------------------------------------------------------------------------------------------
        found = choose_piece(scene, points, rng, args.max_extent)
        if found is None:
            continue
        piece, plane, d = found
        region = ndimage.binary_dilation(piece, iterations=3)

        # ---------------------------------------------------------------------------------------------------------
        # 2. Il taglio nei due modi:
        #   - open
        #   - closed

        # ---------------------------------------------------------------------------------------------------------
        # Metodo "open":
        removed_open = in_piece(g["xyz"], scene, region, plane, d)
        after_open = {k: v[~removed_open] for k, v in g.items()}
        # ---------------------------------------------------------------------------------------------------------

        # ---------------------------------------------------------------------------------------------------------
        # Metodo "closed":
        before, removed, after, n_split, n_added = cut_closed(scene, g, piece, plane, d, depth_inside)
        methods = {"open": (g, removed_open, after_open), "closed": (before, removed, after)}

        # ---------------------------------------------------------------------------------------------------------
        # 3. Selezione delle foto da usare. Si scorrono le viste escluse in ordine casuale e si tengono le prime args.views che
        #    passano due controlli:
        #      1. il pezzo rimosso si vedeva, ovvero occupava almeno 'min_mask_px pixel'.
        #      2. la sua assenza si nota: almeno meta' (min_changed) dei pixel della maschera cambia in modo visibile.
        #        Se dietro al pezzo rimosso è presente lo sfondo bianco, il difetto si nota molto;
        #        se invece c'è un'altra parte dell'oggetto dello stesso colore la foto resta quasi uguale,
        #        e la maschera segnerebbe un difetto che difficilmente si vede.
        #    Se le foto adatte non bastano, si scarta il pezzo e se ne prova un altro.
        # ---------------------------------------------------------------------------------------------------------
        results = {}
        for name in rng.permutation(list(scene.heldout)):
            photo = scene.photo(name)
            image, mask = remove_from_photo(scene, scene.heldout[name], photo, *methods["closed"])
            if mask.sum() < args.min_mask_px:
                continue
            if (np.abs(image - photo).max(axis=2)[mask] > 10 / 255).mean() < args.min_changed:
                continue
            results[str(name)] = image, mask
            if len(results) == args.views:
                break
        if len(results) == args.views:
            break
    else:
        raise RuntimeError("Nessun pezzo adatto trovato: provare un altro seed o un max_extent diverso")

    extent = (np.ptp(np.argwhere(piece), axis=0) + 1) * scene.voxel
    print(f"Pezzo trovato al tentativo {attempt + 1}: {(extent / scene.size * 100).round(1).tolist()} % dell'oggetto "
          f"lungo x, y, z")
    print(f"open: {removed_open.sum()} gaussiane tolte. closed: {n_split} gaussiane divise, {removed.sum()} tolte, "
          f"{n_added} aggiunte per chiudere il taglio")

    # -------------------------------------------------------------------------------------------------------------
    # 4. Salvataggio.
    # -------------------------------------------------------------------------------------------------------------
    rows, mask_px = [], {k: {} for k in methods}
    for name in results:
        photo, ref = scene.photo(name), scene.reference(name)
        save_image(ref, os.path.join(args.out, name + "_ref.png"))
        for method, edit in methods.items():
            image, mask = results[name] if method == "closed" else remove_from_photo(scene, scene.heldout[name],
                                                                                    photo, *edit)
            folder = os.path.join(args.out, method)
            os.makedirs(folder, exist_ok=True)
            save_image(image, os.path.join(folder, name + "_image.png"))
            save_image(mask.astype(np.float32), os.path.join(folder, name + "_mask.png"))
            mask_px[method][name] = int(mask.sum())
            rows.append((f"{name}\n{method}", photo, image, mask, ref))
    save_figure(rows, os.path.join(args.out, "prototype.png"))

    with open(os.path.join(args.out, "missing.json"), "w") as f:
        json.dump({"classname": args.c, "defect": "missing", "seed": args.seed, "plane_point": plane.tolist(),
                   "plane_normal": d.tolist(), "extent": extent.tolist(), "object_size": scene.size,
                   "views": list(results), "n_removed_open": int(removed_open.sum()), "n_split": n_split,
                   "n_removed_closed": int(removed.sum()), "n_added": n_added, "mask_px": mask_px}, f,
                  indent=2)
    print("Pixel della maschera:", json.dumps(mask_px))
    print("Risultati in", args.out)


if __name__ == "__main__":
    main()

# Parte 2, passo 3: la superficie dell'oggetto, su cui appoggiare i difetti.
#
# PERCHE'
# Per mettere una macchia sull'oggetto serve sapere dove passa la sua superficie e come e' orientata. I centri delle
# gaussiane non bastano: sulle parti piatte le gaussiane sono grandi e il loro centro puo' stare ben dentro l'oggetto.
#
# COME
# Si usano le sagome. In ogni vista di training un punto dello spazio che cade fuori dalla sagoma non puo' far parte
# dell'oggetto. Si parte da un blocco pieno di cubetti (voxel) e si eliminano quelli che cadono fuori: come scolpire
# l'oggetto guardandolo da 168 direzioni. Cio' che resta si chiama "visual hull".
#
# LIMITE
# Una cavita' che non si vede in nessuna sagoma (es. l'interno di una scodella) resta piena. In quei punti la
# superficie trovata sta sopra quella vera: splat_density serve a riconoscerli e scartarli.
#
# Questo file usa solo numpy e scipy: non richiede la GPU.
import numpy as np
from scipy import ndimage


def project(points, w2c, focal, width, height):
    # Pixel (colonna, riga) in cui cadono i punti della scena visti dalla camera w2c (convenzione 3DGS)
    cam = points @ w2c[:3, :3].T + w2c[:3, 3]
    return focal * cam[:, 0] / cam[:, 2] + width / 2, focal * cam[:, 1] / cam[:, 2] + height / 2


def carve(silhouettes, w2cs, focal, low, high, voxel, max_outside=1):
    # silhouettes: maschere booleane H x W, vere dove c'e' l'oggetto. low, high: angoli del blocco iniziale.
    # Un voxel si elimina se cade fuori dalla sagoma in piu' di max_outside viste: una vista di tolleranza evita che
    # un difetto in una sola sagoma scavi un buco. Restituisce il blocco di voxel (True = pieno) e la sua origine.
    height, width = silhouettes[0].shape
    low = low - 3 * voxel                               # margine vuoto attorno all'oggetto
    shape = np.ceil((high + 3 * voxel - low) / voxel).astype(int)
    idx = np.indices(shape).reshape(3, -1).T.astype(np.int32)
    outside = np.zeros(len(idx), dtype=np.int16)
    for sil, w2c in zip(silhouettes, w2cs):
        u, v = project(low + (idx + 0.5) * voxel, w2c, focal, width, height)
        u, v = np.floor(u).astype(int), np.floor(v).astype(int)
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        inside[inside] = sil[v[inside], u[inside]]
        outside += ~inside
        keep = outside <= max_outside
        idx, outside = idx[keep], outside[keep]
    solid = np.zeros(shape, dtype=bool)
    solid[tuple(idx.T)] = True
    return solid, low


def surface_points(solid, low, voxel, smooth=1.5):
    # Punti della superficie e normali (verso l'esterno). Il blocco di voxel viene sfumato: la superficie e' dove il
    # valore vale 0.5, e la normale e' la direzione in cui il valore scende piu' in fretta.
    soft = ndimage.gaussian_filter(solid.astype(np.float32), smooth)
    border = solid & ~ndimage.binary_erosion(solid)
    idx = np.argwhere(border)
    grad = np.stack([ndimage.map_coordinates(g, idx.T, order=1) for g in np.gradient(soft)], axis=1)
    norm = np.linalg.norm(grad, axis=1)
    ok = norm > 1e-3
    idx, grad, norm = idx[ok], grad[ok], norm[ok]
    normals = -grad / norm[:, None]
    # il centro del voxel viene spostato lungo la normale fino al valore 0.5 (al massimo di un voxel)
    shift = np.clip((soft[tuple(idx.T)] - 0.5) / norm, -1, 1)
    return low + (idx + 0.5 + normals * shift[:, None]) * voxel, normals


def splat_density(points, xyz, scales, rotations, opacity):
    # Quanto lo splat e' "pieno" in ogni punto: somma di opacita' * sfumatura di tutte le gaussiane. Vicino a 0 vuol
    # dire che li' non c'e' materiale. rotations: matrici N x 3 x 3; scales: N x 3 nello stesso ordine degli assi.
    out = np.zeros(len(points))
    inv = 1 / np.maximum(scales, 2e-3)                  # le gaussiane piattissime valgono come spesse 2 millesimi
    for i, p in enumerate(points):
        local = np.einsum("nji,nj->ni", rotations, p - xyz) * inv
        out[i] = (opacity * np.exp(-0.5 * (local ** 2).sum(axis=1))).sum()
    return out

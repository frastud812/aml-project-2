# AML – Project 2: Pose-Agnostic Anomaly Detection with Gaussian Splatting

Progetto del corso di Advanced Machine Learning (Politecnico di Torino, a.a. 2026-27).
Riproduciamo **SplatPose** sul dataset **MAD-Sim** e lo estendiamo con difetti sintetici creati modificando lo splat
e con un detector addestrato su di essi.

Il codice di partenza è il repository ufficiale di SplatPose ([m-kruse98/SplatPose](https://github.com/m-kruse98/SplatPose)),
il cui README originale è in [README_SPLATPOSE.md](README_SPLATPOSE.md). La licenza del modulo Gaussian Splatting è in
[LICENSE.md](LICENSE.md) (uso non commerciale / ricerca).

## Team e responsabilità

### Parte 1 – Riproduzione di SplatPose e ablation

Lavoriamo tutti in parallelo sullo stesso task, **una classe di MAD-Sim a testa**. Ognuno, sulla propria classe:

1. riproduce SplatPose con le impostazioni di default (210 viste di training, 30k iterazioni di Gaussian Splatting,
   175 passi di raffinamento della posa) e confronta Image e Pixel AUROC con quelli del paper;
2. esegue le ablation: ogni impostazione viene cambiata da sola, con almeno 3 valori, tenendo le altre al default.

La tabella finale dell'ablation è la media sulle quattro classi, quindi **tutti usano gli stessi valori**.

| Persona | Classe | Branch | Notebook |
| --- | --- | --- | --- |
| Stefano Nuzzo | `02Unicorn` | `task1/02Unicorn` | `notebooks/task1/task1_02Unicorn.ipynb` |
| Alessandro Demo | `03Mallard` | `task1/03Mallard` | `notebooks/task1/task1_03Mallard.ipynb` |
| Francesco Fontana | `07Owl` | `task1/07Owl` | `notebooks/task1/task1_07Owl.ipynb` |
| Marilena Delvecchio | `16Cat` | `task1/16Cat` | `notebooks/task1/task1_16Cat.ipynb` |

| Ablation | Default | Valori da provare | Nome della cartella in `runs/` |
| --- | --- | --- | --- |
| Viste di training | 210 | _da concordare_ | `abl_v<N>_it30k_k175` |
| Iterazioni di Gaussian Splatting | 30k | _da concordare_ | `abl_v210_it<N>k_k175` |
| Passi di raffinamento della posa | 175 | _da concordare_ | `abl_v210_it30k_k<N>` |

### Parte 2 – Difetti sintetici

Modificando lo splat creiamo macchie, pezzi mancanti e sbavature con la loro maschera: serviranno nella Parte 3 per
addestrare il detector, perché i difetti veri stanno solo nel test set. Come nella Parte 1, **una classe a testa** (la
stessa), con lo stesso codice e le stesse impostazioni.

**L'idea.** Lo splat si addestra su 168 delle 210 viste di training. Le altre 42 sono foto sane che lo splat non ha mai
visto, come le immagini di test: i difetti si mettono su queste. Il reference è il render dello splat sano alla posa
stimata da SplatPose, con gli stessi piccoli errori che si hanno sul test. Le viste con posa fallita non si usano.

| Passo | Cosa fa | Script in `splat_editing/` | Notebook in `notebooks/` |
| --- | --- | --- | --- |
| 0 | Addestra lo splat su 168 viste | `train_splat_subset.py` | `task2/step0/task2_splat_v168` |
| 1 | Stima la posa delle 42 viste escluse e ne crea il reference | `heldout_poses.py` | `task2/step1/task2_heldout_poses` |
| 2 | Misura dimensione e visibilità delle gaussiane | `gaussian_stats.py` | `task2/step2/task2_gaussian_stats` |
| 3 | Prototipi: confronta due modi di creare ogni difetto | `make_stain.py`, `make_missing.py`, `make_burr.py` | `task2_stain_prototype`, `task2_missing_prototype`, `task2_burr_prototype` |
| 4 | Crea il dataset sintetico completo | `make_dataset.py` | `task2/step4/task2_dataset` |

`scene.py` (splat, foto e renderer) e `surface.py` (superficie dell'oggetto) contengono il codice comune ai passi 3 e 4.
Ogni notebook esiste in versione generica, senza risultati, e in una copia per classe con l'output (`..._<CLASSE>.ipynb`).

**I metodi scelti** con i prototipi del passo 3, uguali per tutte le classi:

| Difetto | Metodo scelto | Metodo scartato e perché |
| --- | --- | --- |
| Stains | `layer`: strato di gaussiane piccole sulla superficie | `recolor`: ricolorando le gaussiane cambiano molti pixel fuori dalla macchia |
| Missing | `closed`: taglio netto, con il buco richiuso | `open`: il bordo del taglio resta sfrangiato |
| Burrs | `solid`: punta irregolare riempita di gaussiane piccole | `few`: poche gaussiane danno una sbavatura sfumata e semitrasparente |

**Il dataset** (passo 4), per ogni classe: 50 difetti per tipo, ognuno su 5 foto, cioè 750 immagini con difetto, più le
foto sane. Dimensioni e colori sono casuali, in intervalli scelti senza guardare le maschere di test.

### Parte 3 – Detector

_Ancora da iniziare._ Cartella prevista: `detector/` (detector single-stream e two-stream). La stessa foto compare in più
immagini del dataset sintetico: training e validation andranno separati **per foto** (colonna `photo` di `images.csv`).

## Struttura del repository

```
.                     codice originale di SplatPose (train_and_render.py, pose_estimation.py, gaussian_splatting/, ...)
submodules/           rasterizer CUDA e simple-knn (submodule git)
notebooks/            notebook Colab: setup, task1/ (Parte 1), task2/ (Parte 2, una cartella per passo)
splat_editing/        Parte 2: operazioni stain / missing / burr e generazione del dataset sintetico
detector/             Parte 3: head single-stream e two-stream, training e valutazione
extensions/           estensione scelta
results/              SOLO le tabelle finali per il report (il metrics.csv "vivo" sta su Drive)
```

## Cosa va su GitHub e cosa su Drive

| GitHub (questo repo) | Google Drive (cartella `aml-project-2`) |
| --- | --- |
| Codice `.py`, notebook (con l'output delle celle) | Dataset MAD-Sim / MAD-Real (`.zip`) |
| Tabelle finali per il report (`results/`) | Splat addestrati (`.ply`), checkpoint (`.pth`), `metrics.csv` |
| README e documentazione | Pose stimate, reference, anomaly map, dataset sintetico |

Il dataset MAD non va mai pubblicato qui (repo pubblico + diritti del dataset). Il `.gitignore` blocca già i
formati pesanti più comuni, ma controllate sempre `git status` prima di un commit.

## Come lavoriamo su Google Drive

La cartella condivisa è `aml-project-2`. Ognuno la aggiunge al proprio Drive (*Condivisi con me* → clic destro →
*Organizza → Aggiungi scorciatoia → Il mio Drive*), così su Colab il percorso è uguale per tutti:
`/content/drive/MyDrive/aml-project-2`.

Principio: **ognuno scrive solo nella propria zona e legge da quelle degli altri; non si sovrascrive mai nulla**
(una nuova versione va in una nuova cartella).

| Cartella | Contenuto | Chi scrive | Chi legge |
| --- | --- | --- | --- |
| `data/` | `MAD-Sim.zip` e `MAD-Sim_3dgs.zip` (preparati con `prepare_lego_ad.py`), `model.zip` (retrieval per `PAD_utils`) | Una persona, una volta sola (sezione 5 del notebook di setup) | Tutti, a ogni sessione |
| `runs/` | Output di SplatPose (Parte 1): splat `.ply`, pose stimate, reference, anomaly map, metriche per classe | Ognuno nelle cartelle della propria classe | Tutti (Parti 2 e 3: splat, pose e reference) |
| `synthetic/` | Parte 2: splat a 168 viste con i risultati dei passi 1-3 (`splat_v168/`) e dataset sintetico (`v1_...`) | Ognuno nelle cartelle della propria classe | Parte 3 |
| `heads/` | Checkpoint del detector (Parte 3) con la configurazione usata | _da decidere_ | Tutti |
| `results/` | `metrics.csv` (una riga per esperimento) e figure qualitative per il report | Tutti, solo aggiungendo righe | Tutti |
| `env/` | Estensioni CUDA già compilate (cache) | Il notebook di setup, in automatico | Il notebook di setup |

`data/` è **in sola lettura**: dopo il primo caricamento non si modifica più.

**Ogni sessione Colab parte da [`notebooks/00_session_setup.ipynb`](notebooks/00_session_setup.ipynb)**: monta Drive,
clona il proprio branch, compila le estensioni CUDA, copia i dati in locale e collega `runs/<EXP>/` su Drive.

### Nomi delle cartelle

Il nome dice con quali impostazioni è stato prodotto il contenuto:

```
runs/repro_v210_it30k_k175/02Unicorn/        riproduzione con impostazioni di default
runs/abl_v100_it30k_k175/02Unicorn/          ablation: 100 viste di training
synthetic/splat_v168/02Unicorn/              splat a 168 viste, con i risultati dei passi 1, 2 e 3
synthetic/v1_stain-missing-burr/02Unicorn/   prima versione del dataset sintetico
heads/two-stream_syn-v1_effnet/              head two-stream addestrato su synthetic v1
```

- In ogni cartella di esperimento c'è un `info.json` con autore, data, impostazioni e **hash del commit git** usato.
- La cartella di riferimento della Parte 1 è `runs/repro_v210_it30k_k175/`: le Parti 2 e 3 lavorano su quella, quindi
  una volta completata una classe nessuno la modifica più.
- Le estensioni usano lo stesso schema con prefisso `ext_` (es. `runs/ext_dinov2_.../`).

### Il dataset sintetico

In `synthetic/v1_stain-missing-burr/<CLASSE>/` ci sono `dataset.zip` con tutte le immagini e, anche fuori dallo zip,
`images.csv`, `settings.json` e `info.json`. Lo zip ha le stesse cartelle di MAD:

```
test/<tipo>/<difetto>_<foto>.png           foto con il difetto (<tipo> = Stains, Missing, Burrs)
ground_truth/<tipo>/<difetto>_<foto>.png   la sua maschera, con lo stesso nome
test/good/<foto>.png                       foto senza difetti
reference/<foto>.png                       render dell'oggetto sano alla posa stimata, uno per foto
defects/<tipo>_<difetto>.json              posizione, dimensioni e colore di ogni difetto
images.csv                                 elenco delle immagini: file, tipo, difetto, foto e misure sulla maschera
```

### Regole pratiche con Colab

1. **I dati si copiano, non si leggono da Drive**: a inizio sessione copiare gli zip da `data/` in `/content` e
   decomprimerli lì. Leggere migliaia di immagini direttamente da Drive è lentissimo.
2. **Salvare su Drive appena un passo finisce** (splat, pose, reference, metriche): se Colab si disconnette si perde
   solo il passo in corso.
3. **Tante immagini piccole → un `.zip` per classe** (dataset sintetico, reference): Drive le gestisce molto meglio.
4. **Il codice non sta su Drive**, sta su GitHub. Su Drive solo dati e risultati.
5. **Non cancellare il lavoro degli altri**: se qualcosa è sbagliato, scriverlo nel gruppo. Il cestino di Drive tiene i
   file 30 giorni.
6. **Un solo `metrics.csv`**: quello vivo è su Drive in `results/`. Alla fine si copiano in `results/` di questo repo
   solo le tabelle finali del report.

## Primo avvio

```bash
git clone --recursive https://github.com/<owner>/aml-project-2.git
cd aml-project-2
```

`--recursive` scarica anche i submodule CUDA. Se avete già clonato senza: `git submodule update --init --recursive`.

## Come lavoriamo con git

**Mai lavorare direttamente su `main`.** Ogni parte del progetto ha un proprio branch di integrazione; il lavoro di
ognuno sta in un branch che parte da lì.

### Branch della Parte 1

```
main
└── task1/base                 integrazione della Parte 1: codice comune + notebook di tutte le classi
    ├── task1/shared-fixes     correzioni e nuove opzioni al codice di SplatPose, che servono a tutti
    ├── task1/02Unicorn        notebook e run della classe 02Unicorn
    ├── task1/03Mallard        notebook e run della classe 03Mallard
    ├── task1/07Owl            notebook e run della classe 07Owl
    └── task1/16Cat            notebook e run della classe 16Cat
```

| Branch | Cosa contiene | Chi ci scrive |
| --- | --- | --- |
| `task1/base` | La versione condivisa della Parte 1. Si modifica solo con Pull Request | Nessuno direttamente |
| `task1/shared-fixes` | Modifiche ai file di SplatPose (`train_and_render.py`, `pose_estimation.py`, ...): correzioni di bug e opzioni per le ablation | Chiunque, con PR verso `task1/base` |
| `task1/<CLASSE>` | Solo il notebook della propria classe (`notebooks/task1_<CLASSE>.ipynb`) | Il responsabile della classe |

Regole:

1. **Il codice di SplatPose si cambia solo su `task1/shared-fixes`**, mai sul branch della propria classe: la
   modifica deve arrivare a tutti, e le quattro classi devono girare con lo stesso codice, altrimenti i risultati
   non sono confrontabili.
2. **Per ricevere le modifiche condivise** (una PR di `task1/shared-fixes` appena accettata), dal branch della
   propria classe:
   ```bash
   git switch task1/<CLASSE>
   git pull
   git merge origin/task1/base
   git push
   ```
   Prima di lanciare un run, controllate di avere l'ultima versione di `task1/base`.
3. **Ogni notebook è un file separato** (`task1_<CLASSE>.ipynb`): così i branch delle classi non toccano mai gli
   stessi file e i merge non hanno conflitti.
4. **Quando una classe è completa** (riproduzione e ablation), si apre una PR da `task1/<CLASSE>` verso `task1/base`.
5. **A fine Parte 1** si apre una PR da `task1/base` verso `main`.

### Branch della Parte 2

```
main
└── task2/base                    integrazione della Parte 2
    ├── task2/splat-v168-shared   codice comune (splat_editing/) e notebook generici
    ├── task2/02Unicorn           notebook con i risultati della classe 02Unicorn
    ├── task2/03Mallard           notebook con i risultati della classe 03Mallard
    ├── task2/07Owl               notebook con i risultati della classe 07Owl
    └── task2/16Cat               notebook con i risultati della classe 16Cat
```

Valgono le regole della Parte 1: il codice comune si cambia su `task2/splat-v168-shared`, e ognuno lo riceve nel proprio
branch con `git merge origin/task2/splat-v168-shared`. Nel branch della classe si salvano solo le copie dei notebook con i
risultati.

**Notebook:** è meglio committarli **con l'output delle celle**, così risultati, tabelle e figure si vedono
direttamente su GitHub senza rieseguire nulla. Attenzione però: gli output cambiano a ogni esecuzione, quindi se due
persone modificano lo stesso notebook su branch diversi il merge darà quasi sicuramente conflitti, difficili da
risolvere a mano. Per questo ognuno modifica solo il notebook della propria classe.

**Da Colab:** il modo più semplice è modificare il codice in locale e usare Colab solo per eseguire
(`git clone` / `git pull` del branch). Per salvare un notebook direttamente da Colab:
*File → Salva una copia in GitHub*, scegliendo il proprio branch (mai `main`).

**Interfacce condivise** (formato pose, reference, maschere, funzione di valutazione): ogni modifica passa da una
PR rivista da chi ne dipende.

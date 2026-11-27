"""Magyar eredményösszefoglaló készítése a mentett mérésekből, tanítás nélkül."""
import csv
import hashlib
import json
import statistics as st
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pdf"
OUT.mkdir(parents=True, exist_ok=True)
PDF = OUT / "cnn_eredmenyek_roviden.pdf"
SOURCES = []


def path(pattern):
    matches = list(ROOT.glob(pattern))
    assert len(matches) == 1, (pattern, matches)
    return matches[0]


def rows(pattern):
    p = path(pattern)
    SOURCES.append(p)
    with p.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def js(pattern):
    p = path(pattern)
    SOURCES.append(p)
    return json.loads(p.read_text(encoding="utf-8"))


def mean(data, field, scale=1):
    return st.mean(float(row[field]) * scale for row in data)


def f(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


old = rows("outputs/milestone2/validation_metrics.csv")[0]
bn_start = js("outputs/milestone2_improved/regularized_5001d945cf8a/validation_metrics.json")
first_ft = js("outputs/milestone5/my_first_finetuning/validation_metrics.json")
early = rows("outputs/milestone5/rgb_augmentation_trial_01/experiment_comparison.csv")
paired = rows("outputs/milestone5/reproducibility/*/paired_differences.csv")
freeze = rows("outputs/milestone6/*/bn_comparison.csv")
lr = rows("outputs/milestone7/*/lr_comparison.csv")
resolution = rows("outputs/milestone8/*/resolution_comparison.csv")
screen = rows("outputs/automatic_experiments/*/screen_results.csv")
confirm = rows("outputs/automatic_experiments/*/confirm_results.csv")
long = rows("outputs/combined_training/*/continuation_comparison.csv")
long_results = [js(f"outputs/combined_training/*/seed_{seed}/result.json") for seed in (42, 43, 44)]
repair = rows("outputs/error_analysis_and_repair/315b0507ad88_first_error_repair_study/screen.csv")
errors = rows("outputs/error_analysis_and_repair/315b0507ad88_first_error_repair_study/all_wrong_top1_before.csv")
persistent = rows("outputs/error_analysis_and_repair/315b0507ad88_first_error_repair_study/wrong_in_all_three_seeds.csv")
queries = rows("outputs/error_analysis_and_repair/315b0507ad88_first_error_repair_study/all_queries_before.csv")
benchmark = js("outputs/milestone2_improved/regularized_5001d945cf8a/verification_and_benchmark.json")
rep_root = path("outputs/milestone5/reproducibility/c93e4e428aeb_first_paired_study")
for name in ("control", "augmentation"):
    original = rows(f"{rep_root.relative_to(ROOT).as_posix()}/seed_42/{name}/history.csv")
    replay = rows(f"{rep_root.relative_to(ROOT).as_posix()}/same_seed_replay/seed_42/{name}/history.csv")
    assert len(original) == len(replay) == 10
    for a, b in zip(original, replay):
        for key in ("loss", "accuracy", "val_map", "val_rank1", "val_rank5"):
            assert abs(float(a[key]) - float(b[key])) <= 1e-5
assert len(errors) == 2198 and len(persistent) == 684
assert all(int(row["best_epoch"]) == 0 for row in repair)
final_map = mean(long, "after_mAP")
assert abs(final_map - 40.956) < .001

FONT_DIR = ROOT / "assets" / "fonts" / "atkinson"
pdfmetrics.registerFont(TTFont("Atkinson", str(FONT_DIR / "AtkinsonHyperlegible-Regular.ttf")))
pdfmetrics.registerFont(TTFont("Atkinson-Bold", str(FONT_DIR / "AtkinsonHyperlegible-Bold.ttf")))
pdfmetrics.registerFontFamily("Atkinson", normal="Atkinson", bold="Atkinson-Bold")
W, H = A4
M, CW = 36, A4[0] - 72
INK = colors.HexColor("#192d3c")
BLUE = colors.HexColor("#236ca0")
GREEN = colors.HexColor("#228069")
MUTED = colors.HexColor("#516472")
LIGHT = colors.HexColor("#edf3f7")
LINE = colors.HexColor("#dce5eb")
c = canvas.Canvas(str(PDF), pagesize=A4)
c.setTitle("CNN kísérletek és a legjobb eddigi megoldás")
c.setAuthor("Biebel Benedek")


def para(text, y, size=10, leading=13.5, x=M, width=CW, color=INK, bold=False):
    style = ParagraphStyle("p", fontName="Atkinson-Bold" if bold else "Atkinson",
                           fontSize=size, leading=leading, textColor=color)
    p = Paragraph(text, style)
    _, height = p.wrap(width, H)
    p.drawOn(c, x, y - height)
    return y - height - 5


def section(text, y):
    return para(text, y, size=12.8, leading=16, bold=True) - 2


def heading(number, title, sub):
    c.setFillColor(BLUE)
    c.rect(M, H - 39, 24, 4, fill=1, stroke=0)
    c.setFont("Atkinson-Bold", 21)
    c.setFillColor(INK)
    c.drawString(M, H - 68, title)
    c.setFont("Atkinson", 9)
    c.setFillColor(MUTED)
    c.drawString(M, H - 86, sub)
    c.setStrokeColor(LINE)
    c.line(M, 35, W-M, 35)
    c.setFont("Atkinson", 8)
    c.drawString(M, 23, "Urban Elements ReID | mérési összefoglaló | 2026. november 7.")
    c.drawRightString(W-M, 23, f"{number} / 3")
    return H - 104


def table(headers, data, widths, y, size=9, padding=3.5):
    normal = ParagraphStyle("t", fontName="Atkinson", fontSize=size, leading=size+2, textColor=INK)
    head = ParagraphStyle("h", parent=normal, fontName="Atkinson-Bold", textColor=colors.white)
    body = [[Paragraph(escape(str(v)), head) for v in headers]]
    body += [[Paragraph(escape(str(v)), normal) for v in row] for row in data]
    t = Table(body, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BLUE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), padding+1),
        ("RIGHTPADDING", (0, 0), (-1, -1), padding+1),
        ("TOPPADDING", (0, 0), (-1, -1), padding),
        ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
        ("LINEBELOW", (0, -1), (-1, -1), .5, LINE),
    ]))
    _, height = t.wrap(CW, H)
    t.drawOn(c, M, y-height)
    return y-height-8


def box(x, y, w, h, text, size=9):
    c.setFillColor(LIGHT)
    c.setStrokeColor(LINE)
    c.roundRect(x, y, w, h, 5, fill=1, stroke=1)
    p = Paragraph(text, ParagraphStyle("box", fontName="Atkinson", fontSize=size,
                                      leading=size+2, alignment=TA_CENTER, textColor=INK))
    _, height = p.wrap(w-8, h)
    p.drawOn(c, x+4, y+(h-height)/2)


def arrow(x1, y1, x2, y2):
    c.setStrokeColor(BLUE)
    c.setFillColor(BLUE)
    c.line(x1, y1, x2, y2)
    if y1 == y2:
        p = c.beginPath()
        p.moveTo(x2, y2)
        p.lineTo(x2-4, y2+2.5)
        p.lineTo(x2-4, y2-2.5)
        p.close()
        c.drawPath(p, stroke=0, fill=1)


def architecture(y):
    widths = [55, 215, 93, CW-55-215-93-30]
    labels = ["RGB<br/>64 x 64", "Konvolúció 32 / 64 / 128<br/>BN + ReLU; két max pooling", "Globális<br/>átlagolás", "128 elemű<br/><b>lineáris vektor</b>"]
    x, top = M, y-34
    for i, (width, label) in enumerate(zip(widths, labels)):
        box(x, top, width, 34, label, 8.5)
        if i < 3:
            arrow(x+width, top+17, x+width+10, top+17)
        x += width+10
    box(M, top-38, 258, 28, "Tanítás: dropout 0,3 + 760-as softmax", 8.7)
    box(M+268, top-38, CW-268, 28, "Keresés: L2-normalizálás + koszinusz", 8.7)
    return top-45


def evolution(y):
    data = [("Első CNN, 3 epoch", float(old["mAP"])*100),
            ("BN-es CNN, 30 epoch", bn_start["mAP"]*100),
            ("Lineáris vektor, 3 seed", mean([r for r in confirm if r["name"] == "embedding_linear"], "mAP", 100)),
            ("Hosszabb tanítás, 3 seed", final_map)]
    left, bw = M+155, CW-205
    for index, (label, value) in enumerate(data):
        yy = y-index*18
        c.setFont("Atkinson", 8.3)
        c.setFillColor(INK)
        c.drawString(M, yy, label)
        c.setFillColor(GREEN if index == 3 else BLUE)
        c.rect(left, yy-1, bw*value/45, 10, fill=1, stroke=0)
        c.setFillColor(INK)
        c.drawString(left+bw*value/45+5, yy, f(value)+"%")
    return y-76


# 1. oldal: mért eredmény, architektúra és rövid reprodukálási leírás.
y = heading(1, "A leghatékonyabb kipróbált CNN", "A tesztek, próbálkozások és a megtartott megoldás röviden")
y = para("A kipróbált megoldások közül a <b>lineáris jellemzővektor + enyhe augmentáció + hosszabb tanítás</b> lett a legjobb. Ez a saját, kisméretű CNN-ünk; nem bizonyítottan minden lehetséges háló optimuma.", y)
stats = [(f(final_map)+"%", "átlagos validációs mAP"),
         (f(mean(long_results, "rank1", 100), 2)+"%", "átlagos Rank-1"),
         ("208 472", "paraméter; GTX 1050, 4 GB")]
card_w = (CW-16)/3
for i, (value, label) in enumerate(stats):
    xx = M+i*(card_w+8)
    c.setFillColor(LIGHT)
    c.roundRect(xx, y-47, card_w, 43, 5, fill=1, stroke=0)
    c.setFillColor(GREEN if i == 0 else INK)
    c.setFont("Atkinson-Bold", 20)
    c.drawString(xx+10, y-26, value)
    c.setFillColor(MUTED)
    c.setFont("Atkinson", 8)
    c.drawString(xx+10, y-39, label)
y -= 55
y = para("Az átlag három külön modellé (seed 42, 43, 44), nem egy összeolvasztott hálóé. A mAP a helyes találatok teljes rangsorát értékeli; a Rank-1 azt, hogy rögtön az első találat helyes-e. <b>A teszthalmazon még nem mértünk.</b>", y, size=8.6, leading=11)
y = section("A megtartott háló felépítése", y)
y = architecture(y)
y = para("A konvolúciós rétegekben marad a ReLU. Csak a 128 elemű jellemzővektor végéről vettük ki. A softmax a tanító objektumazonosítókat tanulja; kereséskor a 128 elemű vektort használjuk. [E1, E3]", y, size=8.7, leading=11.2)
y = section("Az elkészítés rövid menete", y)
steps = [
    ("1. Adatfelosztás", "7811 tanító, 1637 validációs és 1727 tesztkép. Ugyanaz a tárgy nem kerülhet két felosztásba."),
    ("2. Előfeldolgozás", "Képarányt tartó 64 x 64-es átméretezés, fekete kitöltés, pixelérték / 255. Az előkészített képeket cache-ben tároljuk."),
    ("3. Konvolúciós alap", "32/64/128 szűrő, varianciaskálázó inicializálás, batch normalization és ReLU; két max pooling. A globális átlagolás kicsiben tartja a hálót. [E1, E3]"),
    ("4. Tanítás", "Softmax + keresztentrópia. A hibavisszaterjesztés gradienst számol, az Adam módosítja a súlyokat. A tanítási pontosság nem azonos a visszakeresés minőségével. [E2, E3]"),
    ("5. Bevált finomhangolás", "Az alaptanítás után kisebb tanulási rátát és lineáris jellemzővektort próbáltunk. A leghatékonyabb változatot tovább tanítottuk: Adam 0,0001, batch 32, dropout 0,3, enyhe fényerő/kontraszt-módosítás."),
    ("6. Ellenőrzés és mentés", "Legjobb validációs mAP mentése; legfeljebb 20 extra epoch, 5 javulás nélküli epoch után leállítás. Három seed, külön mentésekkel. A folytatás friss Adam-állapotból indul. [E3, E4]"),
]
for title, text in steps:
    y = para(f"<b>{title}.</b> {text}", y, size=8.8, leading=11.4)
y = section("A fejlődés fő állomásai", y)
y = evolution(y-1)
y = para("A fenti történeti állomások tanítási hossza és felépítése is eltér: a teljes növekedés nem tulajdonítható egyetlen módosításnak. Környezet: Python 3.9.5, TensorFlow 2.10.1, GTX 1050.", y, size=7.7, leading=9.5, color=MUTED)
y = section("Fogalmak röviden", y-3)
y = para("<b>Epoch:</b> egy tanítási kör; hagyományos keverésnél az egész tanítóhalmaz bejárása. <b>Seed:</b> a véletlen folyamatok kezdőbeállítása. <b>Augmentáció:</b> módosított tanítóképek, változatlan objektumazonosítóval.", y, size=9.4, leading=12.5)
y = para("<b>BN:</b> a réteg értékeinek normalizálása, tanításkor az adag statisztikáival. <b>Dropout:</b> tanításkor egyes értékek véletlen nullázása. <b>Jellemzővektor:</b> a képet leíró tanult számsor, amellyel a képeket összehasonlítjuk.", y, size=9.4, leading=12.5)
assert y > 43, ("page 1 overflow", y)
c.showPage()

# 2. oldal: a befejezett kísérletcsaládok, elkülönített számítási keretekkel.
y = heading(2, "Kísérletek és eredmények", "Minden érték helyi validációs mAP; a különbségek százalékpontban értendők")
y = para(f"<b>Első alap:</b> 3 epoch: {f(float(old['mAP'])*100)}%. BN-es, hosszabb alap: {f(bn_start['mAP']*100)}%. Első finomhangolás: {f(first_ft['mAP']*100)}%. A BN-es alap tanítása 30 epochig futott; ez nem az eredeti 3 epochos hálóval azonos keretű összevetés.", y, size=8.7, leading=11.2)
y = section("Rövid automatikus előszűrés", y)
y = para("Mindegyik: 1 seed, 5 epoch, közös kezdősúlyok, augmentáció. Az aktivációcsere megváltoztathatja a kezdő mAP-t. Ez finomhangolási próba, nem nulláról tanított aktivációk általános rangsora.", y, size=8.3, leading=10.5)
y = para("Az aktiváció a réteg kimenetét alakítja át. A label smoothing a tanítási célcímkét lágyítja, hogy a helyes osztályhoz ne pontosan 1-es célértéket kérjünk.", y, size=9, leading=10.2)
screen_names = {"control": ("Kontroll: ReLU-s vektor", "Összehasonlítási alap"),
                "dropout_01": ("Dropout 0,1", "Nem javított a rövid próbában"),
                "dropout_05": ("Dropout 0,5", "Ígéretes; nem került a két továbbjutó közé"),
                "smooth_005": ("Label smoothing 0,05", "Nem javított a rövid próbában"),
                "conv_leaky": ("Konvolúciós LeakyReLU", "Nem javított a rövid próbában"),
                "conv_swish": ("Konvolúciós Swish", "Gyengébb; hosszabb tanítás nem vizsgált"),
                "embedding_linear": ("Lineáris jellemzővektor", "Továbbjutott a háromseedes mérésbe"),
                "embedding_tanh": ("Tanh jellemzővektor", "Továbbjutott a háromseedes mérésbe")}
y = table(["Módosítás", "mAP (%)", "Értelmezés"],
          [(screen_names[r["name"]][0], f(float(r["mAP"])*100), screen_names[r["name"]][1]) for r in screen],
          [166, 61, CW-227], y)
y = section("Többseedes összehasonlítások", y)
linear_mean = mean([r for r in confirm if r["name"] == "embedding_linear"], "mAP", 100)
tanh_mean = mean([r for r in confirm if r["name"] == "embedding_tanh"], "mAP", 100)
control_mean = mean([r for r in confirm if r["name"] == "control"], "mAP", 100)
comparisons = [
    ("Enyhe augmentáció", mean(paired,"augmentation",100), mean(paired,"delta_pp"), "Megtartva; kicsi előny"),
    ("BN rögzítése", mean(freeze,"frozen_bn_map"), mean(freeze,"delta_pp"), "Nem tartottuk meg"),
    ("Kisebb ráta: 0,00003", mean(lr,"small_lr_map"), mean(lr,"delta_pp"), "10 epoch alatt gyengébb"),
    ("96 x 96-os bemenet", mean(resolution,"best96_map"), mean(resolution,"delta_pp"), "Gyengébb, kb. 1,74-szer lassabb"),
    ("Lineáris jellemzővektor", linear_mean, linear_mean-control_mean, "Megtartva; a legerősebb módosítás"),
    ("Tanh jellemzővektor", tanh_mean, tanh_mean-control_mean, "Javított, de a lineáris jobb"),
    ("Lineáris + hosszabb tanítás", final_map, mean(long,"gain_pp"), "Megtartva; legfeljebb +20 epoch"),
]
y = table(["Próba (3 seed)", "mAP (%)", "Eltérés", "Döntés"],
          [(name, f(value), ("+" if delta >= 0 else "")+f(delta), note) for name, value, delta, note in comparisons],
          [166, 61, 57, CW-284], y)
y = para("Az első hat sor 10 epochos összevetés. Az augmentáció kontrollja az augmentáció nélküli 35,477%; a következő öt sor kontrollja az augmentációs 35,587%. Az utolsó sor a már lineáris 39,191%-os mentések folytatása, eltérő hosszabb kerettel.", y, size=7.9, leading=10)
y = section("További próbák és működési ellenőrzések", y)
y = para("<b>Sobel-élek:</b> az RGB mellé negyedik csatorna került. Egy előpróbában 35,275% lett, a kontroll 35,277%-a mellett; előnyt nem mutatott. Az első augmentációs előpróba 35,376%-ot adott, utána következett a fenti páros mérés.", y, size=9.4, leading=12.5)
y = para("<b>Reprodukció:</b> azonos seedű újrafuttatás egyezett a megadott tűrésen belül. Ellenőriztük az adat/címke sorrendet, az elkülönített objektumokat, a gradienseket, a mentés/visszatöltést és a korábbi súlyok megőrzését. A rögzített BN és a 96-os súlyátvitel technikai tesztje is sikerült; ettől még a tanításuk nem lett jobb.", y, size=9.4, leading=12.5)
bench = benchmark["input_only_benchmark"]
y = para(f"<b>Adatbetöltés:</b> 512 kép előkészítése meleg cache mellett {f(bench[0]['median_seconds'],3)} s helyett {f(bench[1]['median_seconds'],3)} s volt uint8-cache + skálázással. Ez csak a bemeneti előkészítés ideje, nem a teljes tanítás gyorsulása.", y, size=9.4, leading=12.5)
assert y > 43, ("page 2 overflow", y)
c.showPage()

# 3. oldal: hibamintázatok, korlátozott javítási próba és az eredmények értelmezése.
y = heading(3, "Hibák és a megtartott megoldás", "Mi nem működött, és mi legyen a következő lépés")
y = para(f"<b>{len(errors)} hibás első találat</b> adódott a három modell értékelésében; ez nem ennyi külön kép. <b>{len(persistent)} lekérdezést mindhárom modell elrontott.</b> Modellenként 1613 érvényes lekérdezést értékeltünk; 24-et kihagytunk, mert más kamerából nem volt hozzá helyes pár.", y, size=8.8, leading=11.5)
groups = defaultdict(list)
for row in queries:
    groups[row["category"]].append(float(row["average_precision"])*100)
y = section("Hol maradt a legtöbb nehézség", y)
category_rows = [(name, f(st.mean(values), 2)+"%") for name, values in groups.items()]
y = table(["Kategória", "Átlagos mAP, 3 seed"], category_rows, [CW-180,180], y, size=8.6)
y = para("A példákon hasonló tárgyak, sötét képek és erősen eltérő nézetek látszanak. Ez hibafeltáró megfigyelés, nem bizonyított ok. A hibás találat nem jelent automatikusan rossz adatcímkét; nem töröltünk vagy címkéztünk át képeket.", y, size=9.4, leading=12.5)

validation = rows("outputs/milestone1/validation.csv")
data_dir = ROOT / "data/urban-elements-re-id-challenge-2026/Urban2026"
example = max((r for r in errors if r["seed"] == "42" and r["category"] == "trafficsignal"),
              key=lambda row: int(row["first_positive_rank"]))
indices = [int(example["query_index"]), int(example["top1_index"]), int(example["positive_index"])]
labels = ["Keresett kép", "Hibás első találat", "Helyes tárgy más nézetből"]
image_w, image_h, gap = (CW-20)/3, 82, 10
for i, (index, label) in enumerate(zip(indices, labels)):
    xx = M+i*(image_w+gap)
    c.setFont("Atkinson-Bold", 8.4)
    c.setFillColor(INK)
    c.drawCentredString(xx+image_w/2, y-8, label)
    c.setFillColor(colors.black)
    c.rect(xx, y-20-image_h, image_w, image_h, fill=1, stroke=0)
    c.drawImage(str(data_dir / validation[index]["image_path"]), xx, y-20-image_h,
                width=image_w, height=image_h, preserveAspectRatio=True, anchor="c")
y -= image_h+28
y = para("Ugyanaz a fizikai tábla elölről és hátulról másképp néz ki; a hasonló előlapú másik tábla félreviheti a keresést. Kiválasztott nehéz példa, nem véletlen mintavétel.", y, size=7.8, leading=9.8, color=MUTED)
y = section("A hibák után kipróbált javítási sor", y)
repair_names = {"shuffle_ce":"Hagyományos kontroll", "pk_ce":"8 objektum x 4 kép, osztályozás",
                "pk_triplet_01":"Ugyanez + triplet, súly 0,1", "pk_triplet_03":"Ugyanez + triplet, súly 0,3"}
repair_rows = []
for row in repair:
    history = rows(f"outputs/error_analysis_and_repair/315b0507ad88_first_error_repair_study/screen/seed_42/{row['name']}/history.csv")
    repair_rows.append((repair_names[row["name"]], f(max(float(r["val_map"]) for r in history)*100),
                        f(float(row["mAP"])*100)))
y = table(["1 seed, 5 epoch / változat", "Legjobb új epoch", "Megtartott mAP"],
          repair_rows, [CW-172,86,86], y, size=9)
y = para("A triplet-veszteség az azonos tárgyak vektorait közelíti, a különbözőkét távolítja. A mintavételt és a veszteséget külön kontrolláltuk; ugyanannak a fájlnak az ismétlése nem számít új pozitív párnak. Egyik új epoch sem múlta felül a 40,947%-os kezdőmentést, ezért mindenhol a <b>0. epoch</b> maradt a legjobb. Megerősítő tanítás nem indult. Ez a rövid próba nem cáfolja a módszer általános hasznát.", y, size=9.2, leading=12.3)
y = section("Mit tartunk meg, és mi van még hátra", y)
y = para("<b>A leghatékonyabb kipróbált háló három legjobb mentését tartjuk meg.</b> A 42/43/44-es seed mAP-ja 40,947 / 41,149 / 40,774%. A további próbák külön másolatból induljanak. A beállítások véglegesítése után az érintetlen teszthalmazon is mérni kell; enélkül nem állítunk végső általánosítási eredményt.", y, size=9.4, leading=12.5)
y = para("<b>Előadáskapcsolat és források.</b> [E1] Konvolúciós hálók: konvolúció és pooling. [E2] Hibavisszaterjesztés: gradiens és súlymódosítás. [E3] Hatékony tanítás: skálázás, Adam, batch normalization és dropout. [E4] Konvolúciós hálók: augmentáció. Triplet-veszteség: arXiv:1703.07737. A számok a tesztek és próbálkozások mentett eredményeiből származnak.", y, size=8.3, leading=11.1, color=MUTED)
assert y > 43, ("page 3 overflow", y)
c.save()

manifest = {"pdf": PDF.name, "source": "saved experiment CSV/JSON, not screenshot estimates",
            "measurements": [{"path": str(p.relative_to(ROOT)),
                              "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                             for p in sorted(set(SOURCES))],
            "validation_mAP_mean_percent": final_map,
            "test_evaluated": False, "training_performed": False}
(OUT / "cnn_eredmenyek_forrasok.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print(PDF)

"""Builds the Word report (docx) for the Mumbai CAT-modelling project from the project's own outputs."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pandas as pd
from PIL import Image

from docx_lite import Doc, runs, para

ROOT = Path(r"F:\CAT_MODELING\Mumbai_recreated flood susceptibility map")
OUTD = ROOT / "outputs"
T = OUTD / "tables"
FIG = HERE / "fig"
IMG = HERE / "img"
IMG.mkdir(exist_ok=True)


def prep(src, name, maxw=1600, crop=None, q=88):
    """copy a picture into img/ as a smaller JPEG"""
    im = Image.open(src).convert("RGB")
    if crop:
        im = im.crop(crop)
    if im.width > maxw:
        im = im.resize((maxw, int(im.height * maxw / im.width)), Image.LANCZOS)
    out = IMG / name
    im.save(out, quality=q, optimize=True)
    return out


study = prep(OUTD / "maps/study_area_mumbai_qgis.png", "study.jpg", 1500)
lab_map = prep(OUTD / "maps/flood_labels_clean_map.png", "labels_map.jpg", 1200)
rain_map = prep(OUTD / "maps/rain_over_mumbai_map.png", "rain_map.jpg", 1700)
fno_eval = prep(OUTD / "figures/fno_rain_evaluation_era7_windq_2001.png", "fno_eval.jpg", 1600)
fno_map = prep(OUTD / "maps/fno_predicted_rain_map_era7_windq_2001_raw.png", "fno_map.jpg", 1700)
susc_map = prep(OUTD / "maps/flood_susceptibility_terrain_map_000659.png", "susc_map.jpg", 1300, crop=(92, 144, 920, 1702))
sev_map = prep(OUTD / "maps/severity_of_risk_mumbai_qgis.png", "severity.jpg", 1700)
rve_map = prep(OUTD / "maps/rain_vs_exposure_map_2025-08-20.png", "rve.jpg", 1800)
ward_map = prep(OUTD / "maps/ward_relative_exposure_map.png", "ward_map.jpg", 1200)

d = Doc(title="Flood Exposure and Susceptibility Mapping of Greater Mumbai", author="Abhijith Dharanikkavil")

# ================================================================= cover
F_CAL = '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'


def cover_line(text, rpr, before=0, after=0, jc="center"):
    d.raw_para(runs(text, rpr), jc=jc, before=before, after=after)


cover_line("CAT Modelling Project Report", F_CAL + '<w:b/><w:color w:val="E97132"/><w:sz w:val="22"/>', before=2600, after=500)
cover_line("Flood Exposure and Susceptibility Mapping of Greater Mumbai Using a Fourier Neural Operator for Rainfall, Sentinel-1 Radar Flood Labels and XGBoost",
           F_CAL + '<w:color w:val="156082"/><w:sz w:val="48"/>', after=240)
cover_line("A reproduction and modification of Manna et al. (2025), with building exposure for the 24 wards",
           '<w:i/><w:color w:val="0F9ED5"/><w:sz w:val="22"/>', after=2000)
cover_line("Submitted by  Abhijith Dharanikkavil", '<w:b/><w:sz w:val="30"/>', after=100)
cover_line("26329", '<w:b/><w:sz w:val="26"/>', after=3000)
cover_line("Course: Catastrophe (CAT) Modelling", '<w:b/><w:sz w:val="26"/>', after=80)
cover_line("Indian Institute of Science, Bengaluru", '<w:b/><w:sz w:val="26"/>', after=80)
cover_line("December 2026", '<w:b/><w:sz w:val="26"/>')

# ================================================================= abstract
d.front("Abstract", page_break=True)
d.p("Floods in Greater Mumbai are a yearly monsoon risk, but the maps used to plan for them are often built from a few recorded flood points. "
    "This project rebuilds the flood susceptibility study of Manna et al. (2025) for the whole of Greater Mumbai (475 km²) on a 30 m grid, with a different and fully reproducible workflow. "
    "Nine terrain, land-cover and building layers were prepared. Yearly Sentinel-1 radar flood maps for 2017-2025 (0.65 to 1.56 km² per year after cleaning) were used as flood labels. "
    "A Fourier Neural Operator (FNO) that uses IMD rain and ERA5 wind and humidity at 850 hPa predicted daily rain: on the 2021-2025 test years its error at Mumbai was 26.1 mm/day against 34.4 mm/day for yesterday's rain, "
    "and its F1 score for days with at least 64.5 mm was 0.55. XGBoost then combined terrain and yearly FNO rain to give a flood probability for 3,875,814 cell-years. "
    "It reached ROC-AUC 0.99 on unseen years and 0.95 on unseen 2 km squares, but a simple rule, \"flagged before, flagged again\", was better at the exact cells (PR-AUC 0.51 against 0.35), "
    "and the FNO rain added no skill because the labels give only 36 different yearly rain combinations. "
    "The final terrain-only map puts 1.4 % of the area (5.4 km²) in the High and Very high classes, and these hold 97.5 % of the radar-flagged flood cells (in-sample). "
    "Radar almost never flags built-up cells (1.7 % of the flagged cells), so only 92 of 395,492 buildings reach those classes. "
    "Buildings were therefore ranked by relative terrain exposure: the top 10 % (39,354 buildings) are \"most exposed\", and the wards were graded by their share of such buildings. "
    "L ward (Kurla, 29.1 %) and G/S ward (Worli, 20.9 %) are Very high, six wards are High and eight are Low. The results are relative terrain exposure, not a count of flooded buildings.")
d.p("**Keywords:** flood susceptibility, Fourier Neural Operator, XGBoost, Sentinel-1 SAR, Mumbai, building exposure, SHAP, ward severity", jc="left")

# ================================================================= contents and lists
d.front("List of contents", page_break=True)
d.toc()
d.front("List of figures and tables", page_break=True)
d.p("**Figures**", jc="left", after=40)
d.toc('TOC \\h \\z \\c "Figure"')
d.p("**Tables**", jc="left", after=40, before=120)
d.toc('TOC \\h \\z \\c "Table"')

# ================================================================= 1 introduction
d.h1("1. Introduction", page_break=True)
d.p("Mumbai is a low, coastal megacity. The median ground level in our 30 m grid is only 12 m above sea level, the city is cut by creeks and tidal water, and the south-west monsoon "
    "brings a median of 2,468 mm of rain between June and September. When heavy rain meets high tide, water cannot drain and streets, railway lines and homes flood. "
    "The flood of 26-27 July 2005 is the well-known example: one gauge recorded about 944 mm in 24 hours, while the 25 km IMD grid cell over Mumbai shows only 546 mm for the same day.")
d.p("A flood susceptibility map answers a simple planning question: *where* is flooding most likely? Machine-learning models learn the answer from conditioning factors such as elevation, slope, "
    "land use and distance to water, together with a record of where floods happened. Manna et al. (2025) did this for the Mumbai Metropolitan Region with four models "
    "(Random Forest, ANN, XGBoost and Gradient Boosting Machine) and nine factors. They reported ROC-AUC of 0.89 to 0.93, found that 25.3 % of the region has High or Very high susceptibility, "
    "and found with SHAP that elevation, rainfall and distance to roads matter most.")
d.p("This project follows the same idea but changes three things. **First**, flood labels come from satellite radar (Sentinel-1) for every monsoon from 2017 to 2025, not from a list of flood points. "
    "Radar sees through cloud, and calm flood water looks dark because it reflects the radar beam away from the satellite. "
    "**Second**, rainfall is not a fixed map: a Fourier Neural Operator (FNO) predicts daily rain from past rain and from ERA5 wind and humidity, and its output is given to the flood model. "
    "**Third**, the whole of Greater Mumbai is mapped at 30 m and the result is carried down to 395,492 buildings and the 24 BMC wards, with bar charts and QGIS maps.")
d.p("Radar has a known weakness in cities: water between buildings is not dark because the signal bounces from walls and ground back to the sensor (double bounce). "
    "We measured this weakness and it shapes the way the results must be read (Section 5.2 and Section 6).")
d.h2("1.1 Objectives")
d.bullets([
    "To build a 30 m GIS database: elevation, slope, wetness index, distances, land cover, buildings.",
    "To predict daily rain with an FNO (IMD rain, ERA5 wind and humidity) and test it on 2021-2025.",
    "To make one cleaned Sentinel-1 flood map per monsoon, 2017-2025, as the flood label.",
    "To train XGBoost for the flood probability of each 30 m cell, test it on unseen years and places, and explain it with SHAP.",
    "To produce a five-class susceptibility map and count the buildings in each class and ward.",
    "To present maps and bar charts, and to state what the data can and cannot show.",
])
d.h2("1.2 The reference study and what was changed")
d.p("{tab:cmp} lists the differences between the reference study and this project.")
d.table(["Item", "Manna et al. (2025)", "This project"],
        [["Area", "Mumbai Metropolitan Region", "Greater Mumbai, 475 km² (24 wards)"],
         ["Flood data", "Historical flood points from the municipal database", "Sentinel-1 yearly flood maps, 2017-2025 (30 m)"],
         ["Rainfall", "A rainfall map as one of nine factors", "Daily rain predicted by an FNO, summarised per year"],
         ["Models", "RF, ANN, XGBoost, GBM and their mean", "XGBoost (plus a no-model baseline)"],
         ["Testing", "ROC-AUC on held-out points: 0.89 to 0.93", "Unseen years, unseen 2 km squares, ROC-AUC, PR-AUC, F1"],
         ["Explanation", "SHAP", "SHAP"],
         ["Buildings", "Not counted", "395,492 footprints, ranked and summed per ward"]],
        [2.6, 6.3, 7.5], "Reference study and this project", key="cmp", align=["left", "left", "left"], bold_first_col=True)

# ================================================================= 2 study area
d.h1("2. Study Area")
d.p("The study area is Greater Mumbai, the 475 km² administrative area of the OpenStreetMap boundary (relation 7888990), between about 18.89°N and 19.27°N and 72.77°E and 72.99°E ({fig:study}). "
    "The island city lies in the south, the suburbs run north to Dahisar, and the Sanjay Gandhi National Park hills rise to 488 m in the north-east. "
    "The city is divided into 24 BMC administrative wards, named by letters from A (Colaba) to T (Mulund). "
    "Creeks, mangroves, salt pans and mudflats fringe the east and the north-west.")
d.p("Excluding tidal water, the modelled land area is 461 km² (512,409 cells of 30 m). By land cover, 42.6 % is built-up, 33.6 % is tree cover, 12.7 % is mangrove and 3.1 % is open water. "
    "Overture Maps lists 395,492 building footprints inside the boundary. The monsoon (June to September) supplies most of the yearly rain, "
    "and the four IMD grid cells that cover Mumbai have a mean June-September rain of 2,262 to 2,768 mm (1981-2023), with the most rain on the inland, south-east block.")
d.figure(study, 7.8, "Study area: Greater Mumbai with elevation, rivers, main roads, the airport, 395,492 building footprints and suburb names (QGIS 2.18)", key="study")

# ================================================================= 3 data
d.h1("3. Datasets")
d.table(["Data", "Source", "Resolution / details", "Purpose"],
        [["Copernicus GLO-30 DEM", "ESA Copernicus", "30 m surface model", "Elevation, slope, wetness index"],
         ["ESA WorldCover 2021", "ESA via Google Earth Engine", "10 m, 11 classes (made 30 m by majority)", "Land cover; masking water, wetland, mangrove"],
         ["OpenStreetMap", "OSM contributors via Overpass", "Boundary, 756 waterways, 4,904 main roads, 863 places, wards (admin level 10)", "Distances, wards, map layers"],
         ["Overture Maps buildings", "Overture Maps Foundation", "395,492 footprints inside Mumbai", "Building count and share; exposure"],
         ["Sentinel-1 GRD (VV, IW, descending)", "ESA via Google Earth Engine", "10 m, June-September 2017-2025", "Yearly flood labels"],
         ["JRC Global Surface Water", "EC JRC via Google Earth Engine", "30 m, water seasonality", "Remove permanent water from flood labels"],
         ["IMD gridded daily rain", "India Meteorological Department", "0.25° (about 27 km), 1981-2025", "Rain for the FNO; rain truth"],
         ["ERA5 reanalysis", "ECMWF / Copernicus", "0.25°, daily mean of u, v, q at 850 hPa, May-Sep 2001-2025", "Extra inputs of the FNO"]],
        [3.6, 3.6, 5.4, 3.8], "Datasets used in the study", key="data", align=["left", "left", "left", "left"], size=18)
d.p("**Software and computer.** Python 3.11 with geopandas, rasterio, numpy, pandas, PyTorch 2.15 (CPU) with NeuralOperator 2.0, XGBoost 3.2 and SHAP; Google Earth Engine (JavaScript and Python); "
    "QGIS 2.18 for the printed maps. All layers use WGS 84 / UTM zone 43N (EPSG:32643) on one 30 m grid of 720 × 1392 cells. "
    "Everything ran on a laptop-class computer with 8 CPU cores, 7.9 GB of memory and no GPU.", before=100)

# ================================================================= 4 methodology
d.h1("4. Methodology")
d.p("The workflow has five steps ({fig:flow}). Steps 1 to 3 prepare the inputs: GIS layers, radar flood labels and the FNO rain model. "
    "XGBoost joins them in one feature table and gives a probability for each 30 m cell. The probability is then mapped into five classes and carried to the buildings and the wards.")
d.figure(FIG / "fig_flow.png", 13.2, "Methodology flow chart", key="flow")
d.h2("4.1 Study grid and GIS layers")
d.p("All layers were placed on one 30 m grid (origin 266,190 E, 2,132,070 N). Slope was derived from the DEM, and the topographic wetness index (TWI) was computed with an own priority-flood fill "
    "and D8 flow accumulation. Distances to the coast (tidal water), to rivers and to main roads are Euclidean distances in metres. "
    "WorldCover was resampled to 30 m by the majority class, and Overture footprints were counted and summed into a building count and a building share for every cell. "
    "A land mask removes tidal water (connected to the edge of the grid). Because GLO-30 is a surface model, trees and buildings add noise to the slope (median 2.8°), so slope is an upper estimate.")
d.h2("4.2 Radar flood labels (Sentinel-1)")
d.p("Only the descending Sentinel-1 orbit covers Mumbai. For each monsoon year, the darkest VV backscatter of June-September in each pixel was compared with the median of the dry months. "
    "A pixel is flagged when it fell by at least 3 dB and the darkest value is -15 dB or lower ({tab:radar}). The result is **one flood map per monsoon**, not one map per radar date, "
    "so it records where water appeared at some time during the season. 2016 was dropped because it had only two usable images. "
    "In a first check, flagged pixels were mostly water (43 %), cropland (27 %), bare land and wetland, and only 2.2 % were built-up; many were tidal or permanent water. "
    "Water, wetland and mangrove classes were therefore removed from the training area, leaving 430,646 land cells.")
d.table(["Setting", "Value"],
        [["Sensor and mode", "Sentinel-1 C-band SAR, GRD, IW, VV polarisation, descending orbit"],
         ["Images (example 2020)", "9 dry-season images, 22 monsoon-season images"],
         ["Flood rule", "Darkest VV in June-September at least 3 dB lower than the dry-month median, and -15 dB or lower"],
         ["Masks", "JRC permanent water removed; slope 5° or more removed; patches of fewer than 8 pixels removed"],
         ["Cleaning", "WorldCover water (80), wetland (90) and mangrove (95) removed; 2016 dropped (two images)"],
         ["Output", "One 30 m flag per cell and year, 2017-2025; 255 = not modelled"]],
        [4.0, 12.4], "Settings of the radar flood mapping", key="radar", align=["left", "left"], bold_first_col=True)
d.h2("4.3 Rain data")
d.p("IMD daily gridded rain (0.25°, 1981-2025) was cut to a box of 16 × 16 cells (72.0-75.75°E, 17.25-21.0°N) covering Mumbai and the Konkan coast; 20 % of the cells are sea and are masked. "
    "Only four IMD cells cover Mumbai: (19.00°N, 72.75°E), (19.00°N, 73.00°E), (19.25°N, 72.75°E) and (19.25°N, 73.00°E). IMD rain days run from 08:30 to 08:30 IST. "
    "The 2024 and 2025 files were downloaded with the imdlib package. For the FNO, ERA5 daily means of the wind components (u, v) and specific humidity (q) at 850 hPa were added "
    "for May-September 2001-2025 on the same grid. One gap (v on 12-16 July 2008) was filled by a straight line in time.")
d.h2("4.4 The FNO rain model")
d.p("A Fourier Neural Operator learns a map between fields. Each Fourier layer moves the field into Fourier space, keeps only the lowest waves, multiplies them by learned weights and transforms back, "
    "so the model sees the whole 16 × 16 box at once. The task here is: from the rain of the three previous days and the ERA5 fields of the same days, predict the rain of day *t* "
    "in June-September ({fig:fno}, {tab:fnoset}). Rain is transformed as log(1 + R) and standardised with one global mean and standard deviation from the training years. "
    "The model predicts the change from yesterday and is trained with a weighted squared error that gives more weight to wet days. Three models with different seeds are averaged.")
d.figure(FIG / "fig_fno.png", 15.6, "Structure of the FNO rain model and of one Fourier layer", key="fno")
d.p("Several changes were tried and kept only when they helped: a longer training period, smaller models, averaging, predicting the change from yesterday, heavier weights on wet days, "
    "six changes taken from a practical FNO guide (padding, fewer modes, weight decay, input noise, a channel MLP with dropout, Tucker factorisation) and ERA5 inputs (Section 5.4). "
    "The final model was **frozen**: its weights, predictions and inputs were fingerprinted with SHA-256 so that the flood model always receives the same rain.")
d.table(["Item", "Setting"],
        [["Input (13 channels)", "Rain of days t-3 to t-1 (3), land mask (1), ERA5 u, v, q at 850 hPa of days t-3 to t-1 (9); plus 2 position channels"],
         ["Target and years", "Rain on day t, June-September (122 days a year). Train 2001-2018 (2,196 days), validation 2019-2020 (244), test 2021-2025 (610)"],
         ["Network", "Lifting 15 -> 64 -> 32, 3 Fourier layers (width 32, 8 × 8 modes, GELU), projection 32 -> 64 -> 1; about 254,000 weights per model; 3 seeds averaged"],
         ["Loss and training", "Masked squared error on log(1 + R) with weight 1 + log(1 + R); AdamW, learning rate 0.001, weight decay 0.0001, batch 32; stop when validation loss stops falling"],
         ["Output forms", "Raw prediction, and a quantile-mapped version (curve fitted on 2019-2020) that removes bias and stretches heavy rain"],
         ["Scores", "RMSE, MAE, bias, correlation, NSE, KGE; for rain of at least 10, 35, 64.5 and 115.6 mm: precision, recall, F1, CSI, false-alarm ratio, ROC-AUC"]],
        [3.3, 13.1], "Settings of the FNO rain model", key="fnoset", align=["left", "left"], bold_first_col=True, size=18)
d.h2("4.5 Yearly rain features")
d.p("Because the flood labels are yearly, rain enters the flood model as four yearly numbers for each IMD block, taken from the raw FNO prediction: the June-September total, the wettest day, "
    "the wettest three days and the number of days of at least 64.5 mm. Each 30 m cell takes the numbers of its nearest block. This gives only 36 different rain combinations (9 years × 4 blocks). "
    "The years 2017-2018 were also FNO training years (in-sample); 2019-2020 were validation and 2021-2025 test years.")
d.h2("4.6 XGBoost flood model and its tests")
d.p("The feature table has one row for each land cell and year: 430,646 cells × 9 years = 3,875,814 rows, of which 8,791 (0.227 %) carry a flood flag ({tab:feat}). "
    "XGBoost (binary logistic, learning rate 0.05, depth 6, row and column sampling 0.8) was trained on all flood rows and a random 10 % of the no-flood rows, "
    "with early stopping on the precision-recall area (AUCPR). The cut point for the yes/no scores is the value with the best F1 in the validation year. Three tests were made ({fig:design}):")
d.bullets([
    "**Unseen years:** learn on 2017-2021, choose the cut point on 2022 and test on 2023-2025.",
    "**Unseen places:** hide groups of 2 km squares (153 squares, four rounds), train on the rest and score the hidden squares.",
    "**Baseline without a model (\"memory guess\"):** a cell is called flooded if it was flagged in at least three of the five learning years.",
])
d.figure(FIG / "fig_design.png", 14.2, "Design of the two XGBoost tests (schematic): (a) years, (b) places", key="design")
d.p("Each test was run with terrain and rain, and with terrain only, to see whether the FNO rain helps. Scores are ROC-AUC, PR-AUC, F1, precision and recall; "
    "SHAP values (from XGBoost's own contributions on 100,000 test rows) show which columns matter.")
d.table(["Group", "Columns"],
        [["Terrain (9)", "elevation (m), slope (°), TWI, distance to coast, river and main road (m), land cover (WorldCover code), building share (0-1), building count"],
         ["Rain (4)", "June-September rain total (mm), wettest day (mm), wettest 3 days (mm), days of at least 64.5 mm (from the raw FNO, per IMD block)"],
         ["Label", "1 = flagged as flooded by radar in that monsoon, 0 = not flagged"]],
        [3.0, 13.4], "Columns of the feature table", key="feat", align=["left", "left"], bold_first_col=True)
d.h2("4.7 Flood susceptibility map")
d.p("Because the rain gave no gain (Section 5.5) and a map should not depend on one year, the final map uses a **terrain-only** XGBoost trained on all nine years (450 trees). "
    "Training used only 10 % of the no-flood rows, so the probability was corrected back to the true rate (odds × 0.10). The corrected probability is the chance that radar flags a cell in one monsoon. "
    "Five classes were cut at 0.1 %, 0.5 %, 2 % and 10 %: Very low, Low, Moderate, High and Very high.")
d.h2("4.8 Building exposure and ward severity")
d.p("Each building takes the probability of the 30 m cell under its centre. Because radar rarely flags built-up cells, almost no building reaches the absolute High classes (Section 5.7). "
    "So the buildings were also ranked: the top 10 % (probability of at least 0.0005 %) are called **most exposed**. "
    "For each of the 24 wards, the share of its buildings that are most exposed gives the **ward severity**: Low below 5 %, Moderate 5-10 %, High 10-20 % and Very high 20 % or more (10 % is the city average). "
    "The wards are the OSM polygons of administrative level 10 whose names end in \"Ward\"; every building lies in a ward. "
    "Results are shown in bar charts and in QGIS maps, and one more map places the rain of a chosen day next to the most exposed buildings.")

# ================================================================= 5 results
d.h1("5. Results")
d.h2("5.1 Model layers")
d.p("{tab:layers} and {fig:layers_fig} summarise the nine layers. Half of the modelled land lies below 12 m and 5 % below 2.6 m. The slope is gentle (median 2.8°) except on the park hills and on Mahul hill. "
    "The coast is never far: the median distance is 2.0 km. Roads and rivers are close to most cells (medians 360 m and 380 m). Buildings cover on average 12 % of a 30 m cell.")
rows = []
ls = pd.read_csv(T / "model_layers_summary.csv")
unit = {"elevation_m": ("Elevation", "m", 1), "slope_deg": ("Slope", "degrees", 1), "twi": ("Wetness index (TWI)", "-", 1), "dist_river_m": ("Distance to river", "m", 0),
        "dist_road_m": ("Distance to main road", "m", 0), "dist_coast_m": ("Distance to coast", "m", 0), "building_fraction": ("Building share of the cell", "0-1", 2)}
for _, r in ls.iterrows():
    nm, u, dec = unit[r["layer"]]
    f = lambda v: f"{v:,.{dec}f}"
    rows.append([nm, u, f(r["p5"]), f(r["median"]), f(r["p95"]), f(r["max"])])
d.table(["Layer", "Unit", "5th percentile", "Median", "95th percentile", "Maximum"], rows, [4.6, 1.8, 2.5, 2.4, 2.7, 2.4], "Statistics of the model layers (512,409 land cells)", key="layers", size=18)
d.figure(FIG / "fig_layers.png", 15.4, "Model layers on the 30 m grid (land cells only)", key="layers_fig")

d.h2("5.2 Radar flood labels")
d.p("The cleaned labels flag 0.65 to 1.56 km² a year ({tab:lab}, {fig:labels}), that is 0.17 to 0.40 % of the cells. 2019, the wettest of the nine seasons (4,002 mm), has the largest area.")
ly = pd.read_csv(T / "flood_labels_clean_by_year.csv")
ry = pd.read_csv(T / "rain_mumbai_by_year.csv").set_index("year")
rows = [[int(r.year), f"{r.raw_km2:.2f}", f"{r.clean_km2:.2f}", f"{int(r.positive_cells):,}", f"{r.positive_rate_pct:.3f}", f"{ry.loc[int(r.year), 'junsep_total_mm']:,.0f}"] for r in ly.itertuples()]
d.table(["Year", "Flagged before cleaning (km²)", "Flagged after cleaning (km²)", "Flood cells", "Share of cells (%)", "Mumbai June-Sep rain (mm)"], rows,
        [1.6, 3.4, 3.4, 2.3, 2.6, 3.1], "Radar flood labels per monsoon", key="lab", size=18)
d.figure(FIG / "fig_labels.png", 13.4, "Radar flood labels: (a) flagged area before and after cleaning, (b) share of cells flagged", key="labels")
d.p("The flagged places hardly change from year to year ({fig:labmap}): 86 % of the flood cells of 2023-2025 were already flood cells in 2017-2021 (89 %, 90 % and 78 % for 2023, 2024 and 2025). "
    "They lie in open land: seasonal ponds, salt pans, paddy and low ground at the creeks (Mulund-Vikhroli, Mahul-Chembur, Gorai-Manori-Malad).")
d.figure(lab_map, 6.2, "Sentinel-1 flood squares over Greater Mumbai after cleaning, 2017-2025 (darker = flagged in more monsoons)", key="labmap")
d.p("**Why the city looks empty.** Of the 2,985 cells ever flagged, only 52 (1.7 %) contain buildings, although 37.5 % of all training cells do. "
    "Only 131 of the 8,791 flagged cell-years and 69 buildings are involved. Radar cannot see flooding between buildings, so the labels describe open-land flooding. "
    "This is the main limit of the data and it returns in Section 5.7.")

d.h2("5.3 Rainfall")
d.p("The June-September rain at Mumbai has a median of 2,468 mm (1981-2025) and varied from 1,711 mm (1995) to 4,002 mm (2019) ({fig:rainyears}). "
    "The 2021-2025 test seasons gave 3,218, 2,855, 2,912, 2,967 and 2,752 mm. The wettest single day in the record is 27 July 2005 (546 mm in the grid). "
    "Across the four IMD cells, the south-east (inland) block is the wettest and the south-west block, which holds the island city, is the driest ({fig:rainmap}).")
d.figure(FIG / "fig_rain_years.png", 15.4, "Mumbai rain, mean of the four IMD cells: (a) June-September total, (b) wettest day of each monsoon", key="rainyears")
d.figure(rain_map, 12.6, "Rain over Mumbai from IMD: mean June-September rain and the highest one-day rain, as colour dots on the city map (yellow = less, blue = more)", key="rainmap")

d.h2("5.4 FNO rain model")
d.p("{tab:ver} lists the FNO versions on the test years 2021-2025. Every rain-only version is better than yesterday's rain in RMSE (about 28 against 34 mm/day) but worse at heavy rain, "
    "and changing the network, the training period or the loss gave only small differences (within the noise of five test years). The six changes from the FNO guide did not beat the plain model either. "
    "What helped was **new information**: adding ERA5 wind and humidity at 850 hPa lowered the RMSE at Mumbai from 28.2 to 26.1 mm/day (-7.5 %, and -11.8 % over all land cells) "
    "and raised CSI for rain of at least 64.5 mm from 0.22 to 0.38 ({fig:verfig}). The season number alone gave nothing. This model was frozen.")
d.table(["Version (test 2021-2025, Mumbai 4 cells)", "RMSE (mm/day)", "Bias (mm/day)", "CSI, rain ≥ 64.5 mm"],
        [["Persistence: yesterday's rain", "34.40", "-0.07", "0.257"],
         ["FNO v1: rain only, trained 2001-2018", "28.50", "-5.10", "0.144"],
         ["+ 3 models, start 1981", "28.12", "-4.33", "0.179"],
         ["+ predict the change from yesterday", "28.33", "-4.48", "0.201"],
         ["+ heavier weights on wet days", "27.63", "+0.72", "0.252"],
         ["Six changes from the FNO guide (best and worst)", "28.12 to 28.61", "-3.7 to -4.4", "0.183 to 0.212"],
         ["Control, same years as ERA5 (2001-2018)", "28.20", "-2.77", "0.224"],
         ["Control + season number", "28.33", "-3.25", "0.208"],
         ["**Control + ERA5 wind and humidity (final)**", "**26.09**", "**-0.05**", "**0.375**"]],
        [8.0, 2.8, 2.7, 2.9], "FNO versions tried (raw output)", key="ver", align=["left", "center", "center", "center"], size=18)
d.figure(FIG / "fig_fno_versions.png", 15.4, "Rain-only and ERA5 versions of the FNO at Mumbai: (a) error, (b) catching heavy rain", key="verfig")
d.p("**The final model.** It has a correlation of 0.71 with IMD at Mumbai (persistence 0.54) and an NSE of 0.47 ({tab:met}). Training stopped after about 10 epochs on average because the validation loss "
    "turns up early: the model has about 254,000 weights and 2,196 training days. On the test years the raw output has almost no bias at Mumbai (-0.05 mm/day). "
    "Quantile mapping raises the catch of heavy rain (F1 at 64.5 mm: 0.55 raw, 0.61 mapped) but adds a wet bias (+5.9 mm/day at Mumbai) and false alarms, "
    "so the raw output was used for the flood model. At the 64.5 mm threshold the raw FNO has recall 0.49 and precision 0.62; persistence has 0.41 and 0.41 ({fig:fnoscores}).")
rows = [["Mumbai (4 cells)", "Persistence", "34.40", "19.39", "-0.07", "0.539", "0.08", "0.54"],
        ["Mumbai (4 cells)", "FNO raw", "26.09", "14.40", "-0.05", "0.712", "0.47", "0.70"],
        ["Mumbai (4 cells)", "FNO mapped", "30.19", "16.89", "+5.89", "0.719", "0.29", "0.59"],
        ["All land cells", "Persistence", "21.19", "9.80", "-0.04", "0.594", "0.19", "0.59"],
        ["All land cells", "FNO raw", "15.55", "7.33", "-0.99", "0.752", "0.56", "0.66"],
        ["All land cells", "FNO mapped", "16.88", "7.77", "+0.06", "0.753", "0.48", "0.75"]]
d.table(["Region", "Version", "RMSE", "MAE", "Bias", "Corr.", "NSE", "KGE"], rows, [3.4, 2.9, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6],
        "Error scores of the final FNO on the test years 2021-2025 (mm/day)", key="met", size=18)
d.figure(FIG / "fig_fno_scores.png", 13.0, "Final FNO against persistence: (a) RMSE, (b) F1 for rain at four thresholds (Mumbai)", key="fnoscores")
d.figure(fno_eval, 10.2, "Evaluation of the final FNO: loss curves, predicted against observed rain, Q-Q plot and the wettest test monsoon (2021)", key="fnoeval")
d.figure(fno_map, 10.0, "Rain predicted by the FNO over Mumbai: mean June-September 2021-2025 and the wettest predicted day (20 August 2025)", key="fnomap")
d.p("On the wettest predicted day (20 August 2025) the FNO gives 328 to 443 mm in three blocks where IMD measured 146 to 232 mm: the model overshoots extreme days by about a factor of two, "
    "and 2025 lies above the range it saw in training.")

d.h2("5.5 XGBoost flood model")
d.p("{tab:xgb} and {fig:xgbscores} give the scores. On unseen years the two XGBoost models separate flooded from non-flooded cells very well (ROC-AUC 0.99). "
    "But ROC-AUC is high mostly because the flood places repeat and because 99.8 % of the cells are never flagged. The harder scores are modest: with only 0.23 % of cells flagged, PR-AUC is 0.35 to 0.39 and F1 is 0.43 to 0.46. "
    "The \"memory guess\", which has no model at all, is better at the exact cells (PR-AUC 0.51, F1 0.58). XGBoost wins on ROC-AUC (0.99 against 0.93) because it ranks all cells, including new low places.")
rows = []
d0 = pd.read_csv(T / "xgb_eval_scores.csv")
for r in d0.itertuples():
    if r.part in ("2023", "2024", "2025"):
        continue
    test = "Unseen years" if r.test == "held-out years" else "Unseen places"
    part = "2023-2025" if "pooled" in str(r.part) else "all squares"
    rows.append([test, r.model.capitalize() if r.model != "terrain + rain" else "Terrain + rain", part, f"{r.roc_auc:.3f}", f"{r.pr_auc:.3f}", f"{r.f1:.3f}", f"{r.precision:.3f}", f"{r.recall:.3f}"])
d.table(["Test", "Model", "Data", "ROC-AUC", "PR-AUC", "F1", "Precision", "Recall"], rows, [2.5, 3.0, 2.3, 1.9, 1.8, 1.5, 1.9, 1.5],
        "Scores of the flood models (pooled)", key="xgb", size=18)
d.figure(FIG / "fig_xgb_scores.png", 15.4, "Flood model scores: unseen years (terrain + rain, terrain only, memory guess) and unseen places", key="xgbscores")
d.p("**Unseen places.** When whole 2 km squares are hidden, the baseline is not possible and XGBoost keeps a good ranking (ROC-AUC 0.95 with rain, 0.96 without), but the yes/no scores are low "
    "(PR-AUC 0.11 to 0.12, F1 0.19 to 0.20, precision 0.13 to 0.14, recall 0.36 to 0.37). The model finds low, open, wet-looking land, but cannot say exactly which of these patches radar will flag.")
d.p("**Does the FNO rain help? No.** Terrain only is equal or better in every test. In 2025 the version with rain falls to F1 0.30 and recall 0.22 (terrain only: 0.44 and 0.52; {fig:xgbyears}), possibly because the 2025 FNO "
    "peak (330 mm) lies outside the training range of about 294 mm; this was not proved. The reason is simple: with yearly labels there are only 36 rain combinations, "
    "so rain can only mark a wet or dry year, not a wet or dry day. Flood places do not change with the year, so terrain explains them. "
    "The memory guess is the best of the three in every single test year (F1 0.53 to 0.61).")
d.figure(FIG / "fig_xgb_years.png", 15.4, "Scores for each unseen test year: (a) PR-AUC, (b) F1, (c) recall", key="xgbyears")
d.figure(FIG / "fig_shap.png", 9.2, "Importance of the columns (mean absolute SHAP value)", key="shap")
d.p("{fig:shap} shows that elevation dominates (2.95), followed by distance to road (0.93), slope (0.74), distance to coast (0.68), land cover (0.54) and distance to river (0.43). "
    "The first rain column, the season total, is only seventh (0.31). Manna et al. (2025) also found elevation and distance to roads among the leading factors, but they ranked rainfall second; here rain ranks lower.")

d.h2("5.6 Flood susceptibility map")
d.p("The final map ({fig:suscmap}, {tab:cls}) shows that 96.2 % of the modelled land is Very low. The High and Very high classes cover 1.4 % of the land (5.4 km², 6,009 cells) "
    "but hold 97.5 % of the radar-flagged flood cells (Very high 82.0 %, High 15.5 %), against 0.0 % for Very low ({fig:suscbars}). "
    "The dark patches are the low, flat, open areas at the creeks and at the east and north-west coast. The shares are in-sample, because the final model saw all nine years; "
    "the fair tests are the unseen-years and unseen-places tests of Section 5.5.")
rows = []
sc = pd.read_csv(T / "flood_susceptibility_classes.csv")
for r in sc.itertuples():
    rows.append([r._1, r.probability, f"{r.cells:,}", f"{r.area_km2:.1f}", f"{r.pct_of_area:.2f}", f"{r.pct_of_flagged_flood_cells:.1f}", f"{r.flagged_rate_pct:.2f}"])
d.table(["Class", "Chance of a flag", "Cells", "Area (km²)", "Area (%)", "Flagged flood cells (%)", "Flagged rate (%)"], rows, [2.2, 2.6, 2.0, 2.0, 1.8, 3.2, 2.6],
        "Flood susceptibility classes (final terrain-only model)", key="cls", size=18)
d.figure(susc_map, 6.9, "Flood susceptibility map of Greater Mumbai (terrain-only XGBoost, 30 m); grey = not modelled (water, wetland, mangrove)", key="suscmap")
d.figure(FIG / "fig_susc_bars.png", 15.4, "Susceptibility classes: (a) share of the modelled area, (b) share of the radar-flagged flood cells", key="suscbars")

d.h2("5.7 Buildings and wards")
d.p("**Absolute classes.** Of the 395,492 buildings, 392,822 (99.3 %) are in Very low cells, 461 in Low, 140 in Moderate, 62 in High and 30 in Very high; 1,977 lie in cells that are not modelled ({tab:bcls}). "
    "So only 92 buildings (0.02 %) are in High or Very high cells. This is the result of the radar blind spot described in Section 5.2, not proof that the city is safe: "
    "the building-weighted probability at the 50th, 90th and 99th percentile is only 0.0001 %, 0.0005 % and 0.009 %.")
d.table(["Class", "Very low", "Low", "Moderate", "High", "Very high", "Not modelled", "All"],
        [["Buildings", "392,822", "461", "140", "62", "30", "1,977", "395,492"], ["Share (%)", "99.32", "0.12", "0.04", "0.02", "0.01", "0.50", "100"]],
        [2.2, 2.2, 1.6, 2.0, 1.6, 2.0, 2.6, 2.2], "Buildings in the absolute susceptibility classes", key="bcls", size=18)
d.p("**Relative exposure.** The top 10 % of buildings by probability (39,354, probability at least 0.0005 %) were called most exposed. They sit on lower ground: their median elevation is 6.6 m "
    "against 12.4 m for the other buildings, while their median distance to the coast (2.3 km against 2.1 km) is similar, so this ranking is mainly a low-elevation ranking. "
    "{tab:ward} and {fig:wards} give the result per ward. L ward (Kurla, Chandivali, Saki Naka) has 7,116 most exposed buildings, 29.1 % of its stock and 18.1 % of all most exposed buildings in Mumbai. "
    "G/S ward (Worli, Lower Parel) follows with 20.9 %. Both are Very high. M/W (Chembur, 16.3 %), S, H/E, P/S, P/N, T are High; eight wards are Moderate and eight, mostly on the island city and the west coast, are Low.")
names = {"A": "Colaba, Fort", "B": "Dongri, Masjid", "C": "Kalbadevi, Marine Lines", "D": "Grant Road, Malabar Hill", "E": "Byculla", "F/S": "Parel, Lalbaug", "F/N": "Matunga, Sion, Wadala",
         "G/S": "Worli, Lower Parel", "G/N": "Dadar, Dharavi, Mahim", "H/E": "Bandra East, Santacruz E", "H/W": "Bandra West, Khar", "K/E": "Andheri East", "K/W": "Andheri West, Juhu",
         "P/S": "Goregaon", "P/N": "Malad", "R/S": "Kandivali", "R/C": "Borivali", "R/N": "Dahisar", "L": "Kurla, Chandivali", "M/E": "Govandi, Mankhurd", "M/W": "Chembur",
         "N": "Ghatkopar", "S": "Bhandup, Vikhroli", "T": "Mulund"}
wd = pd.read_csv(T / "buildings_by_ward_relative_exposure.csv")
rows = []
for r in wd.itertuples():
    if r.ward == "ALL MUMBAI":
        rows.append(["All", "Greater Mumbai", f"{r.buildings:,}", f"{r.exposed:,}", f"{r.pct_exposed:.1f}", "100", "-"])
    else:
        rows.append([r.ward, names[r.ward], f"{r.buildings:,}", f"{r.exposed:,}", f"{r.pct_exposed:.1f}", f"{r.share_of_all_exposed_pct:.1f}", r.severity])
d.table(["Ward", "Main areas", "Buildings", "Most exposed", "% exposed", "Share of all exposed (%)", "Severity"], rows, [1.3, 4.5, 2.1, 2.2, 1.9, 2.5, 1.9],
        "Most exposed buildings by ward (top 10 % of buildings; ward severity)", key="ward", bold_last=True, size=17, keep_together=False, align=["center", "left", "center", "center", "center", "center", "center"])
d.figure(FIG / "fig_wards.png", 13.6, "Share of each ward's buildings in the most exposed 10 %, coloured by ward severity", key="wards")
d.figure(sev_map, 10.8, "Flood exposure severity by ward: the 39,354 most exposed buildings (dots, coloured by ward severity) on the study-area map (QGIS 2.18)", key="sevmap")

d.h2("5.8 Rain and exposure together")
d.p("{fig:rve} puts the FNO rain of the wettest predicted day beside the IMD rain of the same day, with the most exposed buildings as red dots (darker = more severe ward). "
    "The dots are the same on both sides because the flood model uses terrain only; the picture shows where heavy rain and exposed buildings meet, not that more rain floods more buildings. "
    "The darkest dots of L ward (Kurla) lie in the eastern block (19.0°N, 73.0°E), which also has the highest FNO and IMD rain ({tab:rvetab}). "
    "In all four blocks the FNO gives 1.3 to 2.2 times the IMD rain on this day.")
d.table(["IMD block (centre)", "Part of Mumbai", "FNO (mm)", "IMD (mm)", "FNO / IMD"],
        [["19.00°N, 72.75°E", "Island city and west suburbs", "328", "146", "2.2"], ["19.00°N, 73.00°E", "Kurla, Chembur, Ghatkopar, Mankhurd", "443", "232", "1.9"],
         ["19.25°N, 72.75°E", "Goregaon to Dahisar, west", "358", "212", "1.7"], ["19.25°N, 73.00°E", "National park hills, Mulund, Bhandup", "191", "149", "1.3"]],
        [3.4, 6.2, 2.3, 2.3, 2.2], "Rain on 20 August 2025 in the four IMD blocks", key="rvetab", align=["left", "left", "center", "center", "center"], size=18)
d.figure(rve_map, 14.0, "FNO rain (left) and IMD rain (right) on 20 August 2025 with the most exposed buildings (red dots) and the 24 wards", key="rve")

# ================================================================= 6 discussion
d.h1("6. Discussion")
d.h2("6.1 Interpretation of results")
d.p("**Terrain decides the map.** Low, flat ground near water carries the susceptibility, as in Manna et al. (2025), where elevation and distance to roads were also leading. "
    "Our ROC-AUC of 0.99 (unseen years) and 0.95 (unseen places) is higher than their 0.89 to 0.93, but the two numbers are not comparable: ours are scored on radar labels in which 99.8 % of cells are negative and the flood places repeat each year. "
    "The more honest figures are the PR-AUC and F1 scores, and the finding that a one-line memory rule beats the model at exact cells.")
d.p("**The FNO is a good rain model but does not improve the flood map.** It beats yesterday's rain at Mumbai (RMSE 26.1 against 34.4 mm/day) and, with ERA5 wind and humidity, catches heavy rain far better than the rain-only version. "
    "Its weakness is the overshoot on extreme days. For the flood map it brings nothing, because the labels are yearly: a flood model that should react to rain needs one label per radar date. "
    "With such labels, the same FNO rain could be joined to every date. This is the most useful next step.")
d.p("**Buildings: relative, not absolute.** Radar does not see between buildings, so the labels almost never mark built-up cells (1.7 %), and an absolute count (92 buildings) would wrongly suggest almost no risk. "
    "The relative ranking is more useful: it says which wards have more of their buildings on low, flat, open-edge ground. "
    "As a qualitative cross-check, Manna et al. (2025) name Kurla, Chembur and Sion as historical hotspots; in our ranking Kurla (L ward) is first (29.1 %) and Chembur (M/W ward) is third (16.3 %), "
    "while Sion (F/N ward, 9.8 %) lies at the city average. This is not a formal validation.")
d.h2("6.2 Limitations")
d.bullets([
    "**Radar labels:** one map per monsoon, no per-date information; flooding in streets and between buildings is invisible, so built-up cells are almost never flagged. Tidal, salt-pan and paddy water may still be counted as flood.",
    "**Rain:** only four IMD cells cover Mumbai; the FNO overshoots extreme days (about two times on 20 August 2025) and 2017-2018 are in its training years.",
    "**Flood model:** very few flagged cells (0.23 %), repeating places and in-sample class shares for the final map; the F1 on unseen places is only about 0.2.",
    "**DEM:** GLO-30 is a surface model, so slope and elevation include buildings and trees; there is no drainage, tide or storm-water data.",
    "**Exposure:** a count of buildings by terrain rank; no building type, floor level, population or damage model.",
    "**Validation:** no independent list of known urban flood spots was used; the Kurla-Chembur-Sion comparison is qualitative.",
])

# ================================================================= 7 conclusion
d.h1("7. Conclusion")
d.p("This project rebuilt a flood susceptibility study for the whole of Greater Mumbai with open data and open software, from a 30 m GIS database through a frozen FNO rain model and a Sentinel-1 labelled XGBoost model to maps, "
    "bar charts and ward results. The FNO with ERA5 wind and humidity predicts Mumbai rain better than persistence (RMSE 26.1 against 34.4 mm/day, F1 0.55 for 64.5 mm), "
    "but it adds no skill to the flood model, because the radar labels are yearly. The terrain-only XGBoost map puts 1.4 % of the land into High and Very high classes, which hold 97.5 % of the radar-flagged cells; "
    "on unseen places it still ranks well (ROC-AUC 0.95), but its exact hits are modest (F1 about 0.2), and a simple memory rule beats it on the same places. "
    "Because radar misses urban flooding, the building result is a relative terrain exposure: 39,354 buildings (top 10 %), with Kurla (L ward, 29.1 %) and Worli (G/S ward, 20.9 %) the Very high wards.")
d.p("**Next steps:** (1) export one Sentinel-1 label per radar date so the FNO rain can matter; (2) add the BMC list of chronic flood spots or the 2005 flood extent as labels for built-up areas and as an independent check; "
    "(3) correct the FNO overshoot on extreme days; (4) add drainage, tide and building-type data for a loss estimate.")

# ================================================================= references
d.h1("References")
refs = [
    "Chen, T., & Guestrin, C. (2016). XGBoost: a scalable tree boosting system. Proceedings of the 22nd ACM SIGKDD Conference, 785-794.",
    "Copernicus DEM (2021). Copernicus Global Digital Elevation Model GLO-30. ESA and Airbus. https://doi.org/10.5270/ESA-c5d3d65",
    "Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D., & Moore, R. (2017). Google Earth Engine: planetary-scale geospatial analysis for everyone. Remote Sensing of Environment, 202, 18-27.",
    "Hersbach, H., et al. (2020). The ERA5 global reanalysis. Quarterly Journal of the Royal Meteorological Society, 146, 1999-2049.",
    "Kossaifi, J., et al. (2024). A library for learning neural operators (NeuralOperator). arXiv:2412.10354.",
    "Li, Z., Kovachki, N., Azizzadenesheli, K., et al. (2021). Fourier neural operator for parametric partial differential equations. International Conference on Learning Representations (ICLR).",
    "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 30.",
    "Manna, H., Das, M., Pramanik, M., Sarkar, S., Mahato, S., Talukdar, S., Alkhuraiji, W. S., & Zhran, M. (2025). Ensemble intelligence for urban resilience: flood susceptibility modeling in Mumbai using advanced machine learning. Geomatics, Natural Hazards and Risk, 16(1), 2588718. https://doi.org/10.1080/19475705.2025.2588718",
    "Overture Maps Foundation (2025). Overture Maps buildings theme. https://overturemaps.org",
    "OpenStreetMap contributors (2024). OpenStreetMap. https://www.openstreetmap.org",
    "Pai, D. S., Sridhar, L., Rajeevan, M., Sreejith, O. P., Satbhai, N. S., & Mukhopadhyay, B. (2014). Development of a new high spatial resolution (0.25° × 0.25°) long period (1901-2010) daily gridded rainfall data set over India. MAUSAM, 65(1), 1-18.",
    "Pekel, J.-F., Cottam, A., Gorelick, N., & Belward, A. S. (2016). High-resolution mapping of global surface water and its long-term changes. Nature, 540, 418-422.",
    "Torres, R., et al. (2012). GMES Sentinel-1 mission. Remote Sensing of Environment, 120, 9-24.",
    "Zanaga, D., et al. (2022). ESA WorldCover 10 m 2021 v200. Zenodo. https://doi.org/10.5281/zenodo.7254221",
]
for r in refs:
    d.add(para(runs(r), "ListBullet", jc="left"))

out = HERE / "Mumbai_flood_report.docx"
d.save(str(out))
print("saved", out, "figures", d.fig_n, "tables", d.tab_n)

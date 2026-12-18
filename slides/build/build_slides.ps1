param([string]$Pptx, [string]$PngDir, [string]$Pdf)
# Builds the 14-slide deck for the Mumbai CAT-modelling project with PowerPoint (COM), exports pictures + PDF.
$B = "C:\Users\ABHIJITH\AppData\Local\Temp\claude\s\819086181410\scratchpad\report_build"
$F = "$B\fig"; $I = "$B\img"

function P($v) { [single]($v * 72) }
function C($h) { [Convert]::ToInt32($h.Substring(0, 2), 16) + 256 * [Convert]::ToInt32($h.Substring(2, 2), 16) + 65536 * [Convert]::ToInt32($h.Substring(4, 2), 16) }
$NAVY = '0F4761'; $TEAL = '0F9ED5'; $ORANGE = 'E97132'; $TINT = 'EAF3F8'; $GREY = '595959'; $TXT = '262626'

function New-Slide($title, $notes) {
    $s = $script:pres.Slides.AddSlide($script:pres.Slides.Count + 1, $script:lay)
    $s.Shapes.Title.TextFrame.TextRange.Text = $title
    $s.HeadersFooters.SlideNumber.Visible = -1
    $s.NotesPage.Shapes.Placeholders.Item(2).TextFrame.TextRange.Text = $notes
    return $s
}
function Add-Txt($s, $x, $y, $w, $h, $text, $size, $bold, $color, $align) {
    $tb = $s.Shapes.AddTextbox(1, (P $x), (P $y), (P $w), (P $h))
    $tf = $tb.TextFrame; $tf.WordWrap = -1; $tf.AutoSize = 0
    $tf.MarginLeft = 0; $tf.MarginRight = 0; $tf.MarginTop = 0; $tf.MarginBottom = 0
    $tr = $tf.TextRange; $tr.Text = $text
    $tr.Font.Name = 'Calibri'
    $tr.Font.Size = $size
    $tr.Font.Bold = [int]$bold
    $rgb = (C $color)
    $tr.Font.Color.RGB = $rgb
    $tr.ParagraphFormat.Alignment = $align
    return $tb
}
function Add-Bul($s, $x, $y, $w, $h, $items, $size, $bullet = $true) {
    $tb = $s.Shapes.AddTextbox(1, (P $x), (P $y), (P $w), (P $h))
    $tf = $tb.TextFrame; $tf.WordWrap = -1; $tf.AutoSize = 0
    $tf.MarginLeft = 0; $tf.MarginRight = 0; $tf.MarginTop = 0; $tf.MarginBottom = 0
    $plain = @(); $bl = @()
    foreach ($it in $items) {
        if ($it.Contains('|')) { $a = $it.Split('|', 2); $plain += ($a[0] + $a[1]); $bl += $a[0].Length } else { $plain += $it; $bl += 0 }
    }
    $tr = $tf.TextRange; $tr.Text = ($plain -join "`r")
    $tr.Font.Name = 'Calibri'; $tr.Font.Size = $size; $tr.Font.Color.RGB = (C $TXT)
    $tr.ParagraphFormat.Alignment = 1
    if ($bullet) {
        $tr.ParagraphFormat.Bullet.Visible = -1; $tr.ParagraphFormat.Bullet.Character = 8226
        $tf.Ruler.Levels.Item(1).FirstMargin = 0; $tf.Ruler.Levels.Item(1).LeftMargin = 18
    } else {
        $tr.ParagraphFormat.Bullet.Visible = 0
        $tf.Ruler.Levels.Item(1).FirstMargin = 0; $tf.Ruler.Levels.Item(1).LeftMargin = 0
    }
    $tr.ParagraphFormat.LineRuleAfter = 0; $tr.ParagraphFormat.SpaceAfter = 9
    for ($i = 1; $i -le $plain.Count; $i++) { if ($bl[$i - 1] -gt 0) { $tr.Paragraphs($i).Characters(1, $bl[$i - 1]).Font.Bold = -1 } }
    return $tb
}
function Add-Pic($s, $path, $x, $y, $w, $h, $alt) {
    $pic = $s.Shapes.AddPicture($path, 0, -1, 0, 0, -1, -1)
    $sc = [Math]::Min((P $w) / $pic.Width, (P $h) / $pic.Height)
    $pic.LockAspectRatio = -1
    $pic.Width = [single]($pic.Width * $sc)
    $pic.Left = [single]((P $x) + ((P $w) - $pic.Width) / 2)
    $pic.Top = [single]((P $y) + ((P $h) - $pic.Height) / 2)
    $pic.AlternativeText = $alt
    return $pic
}
function Add-Card($s, $x, $y, $w, $h, $big, $label, $fill, $bigcol, $bigsize, $labsize, $align, $anchor) {
    $sh = $s.Shapes.AddShape(5, (P $x), (P $y), (P $w), (P $h))
    $sh.Adjustments.Item(1) = 0.07
    $sh.Fill.ForeColor.RGB = (C $fill); $sh.Line.Visible = 0; $sh.Shadow.Visible = 0
    $tf = $sh.TextFrame; $tf.WordWrap = -1; $tf.AutoSize = 0
    $tf.MarginLeft = 10; $tf.MarginRight = 10; $tf.MarginTop = 6; $tf.MarginBottom = 6; $tf.VerticalAnchor = $anchor
    $tr = $tf.TextRange; $tr.Text = $big + "`r" + $label
    $tr.Font.Name = 'Calibri'; $tr.ParagraphFormat.Alignment = $align
    $p1 = $tr.Paragraphs(1); $p1.Font.Size = $bigsize; $p1.Font.Bold = -1; $p1.Font.Color.RGB = (C $bigcol)
    $p2 = $tr.Paragraphs(2); $p2.Font.Size = $labsize; $p2.Font.Bold = 0; $p2.Font.Color.RGB = (C '404040')
    return $sh
}
function Add-Tbl($s, $x, $y, $data, $colw, $fs, $rowh, $alt) {
    $nr = $data.Count; $nc = $data[0].Count
    $tw = 0; foreach ($cw in $colw) { $tw += $cw }
    $sh = $s.Shapes.AddTable($nr, $nc, (P $x), (P $y), (P $tw), (P ($rowh * $nr)))
    $sh.AlternativeText = $alt
    $t = $sh.Table
    for ($c = 1; $c -le $nc; $c++) { $t.Columns.Item($c).Width = (P $colw[$c - 1]) }
    for ($r = 1; $r -le $nr; $r++) {
        for ($c = 1; $c -le $nc; $c++) {
            $cell = $t.Cell($r, $c)
            $tf = $cell.Shape.TextFrame
            $tf.MarginTop = 2; $tf.MarginBottom = 2; $tf.MarginLeft = 5; $tf.MarginRight = 5; $tf.VerticalAnchor = 3
            $tr = $tf.TextRange; $tr.Text = [string]$data[$r - 1][$c - 1]
            $tr.Font.Name = 'Calibri'; $tr.Font.Size = $fs
            if ($c -eq 1) { $tr.ParagraphFormat.Alignment = 1 } else { $tr.ParagraphFormat.Alignment = 2 }
            if ($r -eq 1) {
                $cell.Shape.Fill.ForeColor.RGB = (C $TEAL); $tr.Font.Bold = -1; $tr.Font.Color.RGB = (C 'FFFFFF')
            } else {
                if ($r % 2 -eq 0) { $cell.Shape.Fill.ForeColor.RGB = (C 'FFFFFF') } else { $cell.Shape.Fill.ForeColor.RGB = (C $TINT) }
                $tr.Font.Bold = 0; $tr.Font.Color.RGB = (C $TXT)
            }
        }
        $t.Rows.Item($r).Height = (P $rowh)
    }
    return $sh
}
function Add-Cap($s, $x, $y, $w, $text) { return (Add-Txt $s $x $y $w 0.3 $text 12 0 $GREY 2) }

$before = @(Get-Process POWERPNT -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id)
$app = $null
try {
    $app = New-Object -ComObject PowerPoint.Application
    $script:pres = $app.Presentations.Add(0)
    $pres.PageSetup.SlideWidth = 960; $pres.PageSetup.SlideHeight = 540
    $pres.SlideMaster.Theme.ThemeFontScheme.MajorFont.Item(1).Name = 'Calibri'
    $pres.SlideMaster.Theme.ThemeFontScheme.MinorFont.Item(1).Name = 'Calibri'
    $script:lay = $null
    foreach ($l in $pres.SlideMaster.CustomLayouts) { if ($l.Name -eq 'Title Only') { $script:lay = $l } }
    $t = $lay.Shapes.Title
    $t.Left = (P 0.5); $t.Top = (P 0.3); $t.Width = (P 12.33); $t.Height = (P 1.0)
    $t.TextFrame.VerticalAnchor = 3; $t.TextFrame.WordWrap = -1; $t.TextFrame.AutoSize = 0
    $t.TextFrame.MarginLeft = 0; $t.TextFrame.MarginRight = 0
    $tr = $t.TextFrame.TextRange
    $tr.Font.Name = 'Calibri'; $tr.Font.Size = 28; $tr.Font.Bold = -1; $tr.Font.Color.RGB = (C $NAVY); $tr.ParagraphFormat.Alignment = 1

    # ---------------------------------------------------------------- 1 title
    $s = New-Slide "Flood Exposure and Susceptibility Mapping of Greater Mumbai" "Good morning. This is my CAT modelling project. I rebuilt a flood susceptibility study for Greater Mumbai with three changes: radar flood labels, an FNO rain model, and a map carried down to buildings and wards."
    $s.HeadersFooters.SlideNumber.Visible = 0
    $s.FollowMasterBackground = 0; $s.Background.Fill.ForeColor.RGB = (C $NAVY)
    $t1 = $s.Shapes.Title; $t1.Left = (P 0.8); $t1.Top = (P 1.6); $t1.Width = (P 11.7); $t1.Height = (P 2.0)
    $t1.TextFrame.TextRange.Font.Size = 42; $t1.TextFrame.TextRange.Font.Color.RGB = (C 'FFFFFF'); $t1.TextFrame.VerticalAnchor = 3
    Add-Txt $s 0.8 1.05 8 0.4 "CAT MODELLING PROJECT" 16 -1 $ORANGE 1 | Out-Null
    Add-Txt $s 0.8 3.75 11.7 0.9 "Fourier Neural Operator rainfall, Sentinel-1 radar flood labels and XGBoost" 22 0 '9FD8F2' 1 | Out-Null
    Add-Txt $s 0.8 5.3 11.7 0.45 "Abhijith Dharanikkavil  |  Roll no. 26329" 20 -1 'FFFFFF' 1 | Out-Null
    Add-Txt $s 0.8 5.8 11.7 0.45 "Catastrophe (CAT) Modelling  |  Indian Institute of Science, Bengaluru  |  December 2026" 16 0 'D9E6EE' 1 | Out-Null

    # ---------------------------------------------------------------- 2 aim
    $s = New-Slide "We rebuilt a Mumbai flood study with three changes" "The reference study is Manna et al. 2025 for the Mumbai Metropolitan Region. They used flood points and four machine-learning models. I kept the idea but changed the flood data, the rainfall and the end result. Instead of only a map, I count buildings and wards."
    $cw = 3.95; $gap = 0.24
    Add-Card $s 0.5 1.55 $cw 2.9 "1  Radar flood labels" "A Sentinel-1 flood map for every monsoon, 2017-2025, instead of a list of recorded flood points. Radar sees through cloud." $TINT $NAVY 24 19 1 1 | Out-Null
    Add-Card $s (0.5 + $cw + $gap) 1.55 $cw 2.9 "2  FNO rainfall" "A Fourier Neural Operator predicts daily rain from IMD rain plus ERA5 wind and humidity, then feeds the flood model." $TINT $NAVY 24 19 1 1 | Out-Null
    Add-Card $s (0.5 + 2 * ($cw + $gap)) 1.55 $cw 2.9 "3  Buildings and wards" "A 30 m map of all Greater Mumbai, carried down to 395,492 buildings and the 24 BMC wards." $TINT $NAVY 24 19 1 1 | Out-Null
    Add-Txt $s 0.5 4.9 12.3 0.4 "Reference study" 20 -1 $ORANGE 1 | Out-Null
    Add-Txt $s 0.5 5.4 12.3 1.5 "Manna et al. (2025): Mumbai Metropolitan Region, four machine-learning models, ROC-AUC 0.89 to 0.93. Elevation, rainfall and distance to roads mattered most. Our results are checked on unseen years and unseen places, not only with ROC-AUC." 19 0 $TXT 1 | Out-Null

    # ---------------------------------------------------------------- 3 study area
    $s = New-Slide "Study area: Greater Mumbai, 475 km² on a 30 m grid" "Greater Mumbai has 24 wards, named A to T. After removing tidal water the modelled land is 461 square kilometres, 512,409 cells of 30 metres. Overture Maps lists 395,492 building footprints."
    Add-Pic $s "$I\study.jpg" 0.5 1.4 4.3 5.6 "QGIS map of Greater Mumbai with elevation, rivers, roads and buildings" | Out-Null
    Add-Card $s 5.2 1.5 3.7 1.5 "475 km²" "Greater Mumbai boundary" $TINT $NAVY 32 15 2 3 | Out-Null
    Add-Card $s 9.1 1.5 3.7 1.5 "461 km²" "modelled land (tidal water removed)" $TINT $NAVY 32 15 2 3 | Out-Null
    Add-Card $s 5.2 3.2 3.7 1.5 "395,492" "building footprints" $TINT $NAVY 32 15 2 3 | Out-Null
    Add-Card $s 9.1 3.2 3.7 1.5 "24" "BMC wards (A to T)" $TINT $NAVY 32 15 2 3 | Out-Null
    Add-Txt $s 5.2 5.0 7.6 0.35 "Data used" 16 -1 $ORANGE 1 | Out-Null
    Add-Txt $s 5.2 5.4 7.6 1.6 "Copernicus DEM, ESA WorldCover, OpenStreetMap, Overture buildings, Sentinel-1 radar, JRC water, IMD rain (0.25°) and ERA5 wind and humidity." 16 0 $TXT 1 | Out-Null

    # ---------------------------------------------------------------- 4 method
    $s = New-Slide "Method: five steps from data to ward map" "The workflow has five steps. Steps one to three prepare the inputs: GIS layers, radar flood labels and the FNO rain model. XGBoost joins them in one table with 3.9 million cell-years. The probability is then mapped to classes and counted for buildings and wards."
    Add-Pic $s "$F\fig_flow.png" 0.5 1.4 8.0 5.6 "Methodology flow chart" | Out-Null
    Add-Bul $s 8.9 1.8 3.95 5.0 @("1  |Nine GIS layers on a 30 m grid", "2  |FNO rain model, frozen", "3  |Radar flood labels, 2017-2025", "4  |XGBoost: probability for 3,875,814 cell-years", "5  |Susceptibility map, buildings and wards") 20 $false | Out-Null

    # ---------------------------------------------------------------- 5 layers
    $s = New-Slide "Nine layers describe terrain, land cover and buildings" "These are the nine layers. Half of the land lies below 12 metres. The slope is gentle. The coast is never far. Later the model shows that elevation is the main driver."
    Add-Pic $s "$F\fig_layers.png" 0.5 1.4 7.6 5.6 "Eight map panels of the model layers" | Out-Null
    Add-Bul $s 8.5 1.7 4.35 5.2 @("Elevation: |median 12 m, 5 % of land below 2.6 m", "Slope: |median 2.8° (a surface model, so trees and buildings add noise)", "Distances: |coast 2.0 km, main road 360 m, river 380 m (medians)", "Buildings: |about 12 % of an average 30 m cell", "Also used: |wetness index and WorldCover land cover") 18 | Out-Null

    # ---------------------------------------------------------------- 6 labels
    $s = New-Slide "Radar flood labels flag open land, not the built-up city" "For each monsoon I took the darkest radar value and compared it with the dry months. After cleaning water, wetland and mangrove, 0.65 to 1.56 square kilometres are flagged each year. The same places are flagged again and again. Only 1.7 percent of flagged cells have buildings, because radar cannot see water between buildings."
    Add-Pic $s "$F\fig_labels.png" 0.5 1.4 7.6 2.75 "Flagged flood area per year and share of cells" | Out-Null
    Add-Card $s 0.5 4.5 2.4 2.2 "0.65-1.56" "km² flagged per year after cleaning" $TINT $NAVY 26 15 2 3 | Out-Null
    Add-Card $s 3.1 4.5 2.4 2.2 "86 %" "of 2023-25 flood cells were flagged before" $TINT $NAVY 26 15 2 3 | Out-Null
    Add-Card $s 5.7 4.5 2.4 2.2 "1.7 %" "of flagged cells contain buildings" 'FDEBDD' $ORANGE 26 15 2 3 | Out-Null
    Add-Pic $s "$I\labels_map.jpg" 8.9 1.35 3.5 5.2 "Map of flagged flood squares 2017-2025" | Out-Null
    Add-Cap $s 8.4 6.6 4.5 "Squares flagged in 2017-2025 (darker = more years)" | Out-Null

    # ---------------------------------------------------------------- 7 FNO
    $s = New-Slide "FNO rain model: from three past days to today's rain" "A Fourier Neural Operator takes the whole 16 by 16 rain box and learns how weather patterns move. Inputs are three days of IMD rain, the land mask, and ERA5 wind and humidity at 850 hPa. It has about 254,000 weights, three seeds are averaged, and the model was frozen with fingerprints so the flood model always gets the same rain."
    Add-Pic $s "$F\fig_fno.png" 0.5 1.4 8.1 4.7 "Diagram of the FNO and of one Fourier layer" | Out-Null
    Add-Txt $s 0.5 6.25 8.1 0.7 "It predicts the change from yesterday; wet days get more weight." 16 0 $GREY 1 | Out-Null
    Add-Bul $s 9.0 1.7 3.85 5.2 @("Input: |13 channels = 3 days of IMD rain, land mask, ERA5 u, v and humidity (850 hPa)", "Network: |3 Fourier layers, 8 × 8 modes, about 254,000 weights", "Training: |2001-2018; validation 2019-20; test 2021-25", "3 seeds |averaged, then frozen with SHA-256 fingerprints") 17 | Out-Null

    # ---------------------------------------------------------------- 8 FNO results
    $s = New-Slide "The FNO beats yesterday's rain; ERA5 wind and humidity helped most" "On the test years 2021 to 2025, the FNO error at Mumbai is 26.1 millimetres per day against 34.4 for yesterday's rain. For heavy rain of 64.5 millimetres or more, F1 is 0.55 against 0.41. Adding ERA5 wind and humidity cut the error by 7.5 percent. The weak point: on 20 August 2025 the FNO gives about twice the IMD rain."
    Add-Pic $s "$F\fig_fno_scores.png" 0.5 1.4 7.2 2.75 "Error and F1 of the FNO against yesterday's rain" | Out-Null
    Add-Pic $s "$F\fig_fno_versions.png" 0.5 4.3 7.2 2.75 "Rain-only and ERA5 versions of the FNO" | Out-Null
    Add-Card $s 8.1 1.5 4.7 1.6 "26.1 vs 34.4" "RMSE (mm/day) at Mumbai: FNO vs yesterday's rain" $TINT $NAVY 28 15 2 3 | Out-Null
    Add-Card $s 8.1 3.25 4.7 1.6 "0.55 vs 0.41" "F1 for rain of 64.5 mm or more" $TINT $NAVY 28 15 2 3 | Out-Null
    Add-Card $s 8.1 5.0 4.7 1.6 "-7.5 %" "error after adding ERA5 wind and humidity" $TINT $NAVY 28 15 2 3 | Out-Null

    # ---------------------------------------------------------------- 9 XGBoost tests
    $s = New-Slide "XGBoost is tested on unseen years and unseen places" "XGBoost was trained on 3.9 million cell-years of which only 0.23 percent are flooded. I tested it on three unseen years and on hidden 2 kilometre squares. ROC-AUC is very high, but the stricter scores are modest. A simple memory rule with no model, flagged in at least three of five learning years, is better at the exact cells."
    Add-Pic $s "$F\fig_design.png" 0.5 1.4 7.0 2.75 "Design of the two tests" | Out-Null
    Add-Pic $s "$F\fig_xgb_scores.png" 0.5 4.3 7.0 2.75 "ROC-AUC, PR-AUC and F1 of the flood models" | Out-Null
    Add-Bul $s 7.9 1.6 4.95 5.3 @("Unseen years: |ROC-AUC 0.99, but F1 only 0.43-0.46", "Unseen places: |ROC-AUC 0.95, F1 only 0.19-0.20", "Memory guess |(no model) beats XGBoost at exact cells: PR-AUC 0.51 vs 0.35-0.39", "Why: |0.23 % of cells are flooded and the same places flood every year") 18 | Out-Null

    # ---------------------------------------------------------------- 10 SHAP
    $s = New-Slide "Elevation drives the model; FNO rain adds no skill" "SHAP shows elevation is by far the strongest column, then distance to road and slope. The rain columns rank seventh and lower. The reason is that yearly labels give only 36 different rain combinations, so rain can only tell a wet year from a dry year. In 2025 the model with rain even gets worse."
    Add-Pic $s "$F\fig_shap.png" 0.5 1.4 5.3 3.9 "Mean absolute SHAP value of each column" | Out-Null
    Add-Pic $s "$F\fig_xgb_years.png" 5.95 1.4 6.9 2.45 "Scores for each unseen test year" | Out-Null
    Add-Bul $s 6.0 4.15 6.85 3.0 @("Elevation |2.95, distance to road 0.93, slope 0.74; rain season total only 0.31 (7th)", "Only 36 |different rain combinations in the yearly labels", "2025: |with rain F1 0.30; terrain only 0.44") 18 | Out-Null
    Add-Txt $s 0.5 5.6 5.3 1.2 "Same leaders as Manna et al. (2025): elevation and roads. They ranked rainfall second; here it ranks lower." 16 0 $GREY 1 | Out-Null

    # ---------------------------------------------------------------- 11 susceptibility
    $s = New-Slide "Final map: 1.4 % of the land holds 97.5 % of radar-flagged floods" "The final map uses terrain only, trained on all nine years. Very low covers 96 percent of the land. High and Very high cover 1.4 percent, 5.4 square kilometres, but hold 97.5 percent of the flagged flood cells. These shares are in-sample, because the model saw all nine years."
    Add-Pic $s "$I\susc_map.jpg" 0.5 1.35 3.0 5.65 "Flood susceptibility map of Greater Mumbai" | Out-Null
    Add-Pic $s "$F\fig_susc_bars.png" 3.9 1.4 8.9 3.1 "Share of area and share of flagged flood cells per class" | Out-Null
    $tbl = @( @("Class", "Area (%)", "Flagged flood cells (%)"), @("Very low", "96.17", "0.0"), @("Low", "1.49", "0.3"), @("Moderate", "0.94", "2.1"), @("High", "0.89", "15.5"), @("Very high", "0.51", "82.0") )
    Add-Tbl $s 3.9 4.65 $tbl @(2.6, 2.4, 3.9) 15 0.36 "Susceptibility classes: area and flagged flood cells" | Out-Null
    Add-Txt $s 3.9 6.9 8.9 0.35 "Shares are in-sample: the final model saw all nine years." 12 0 $GREY 1 | Out-Null

    # ---------------------------------------------------------------- 12 wards
    $s = New-Slide "Buildings: ranked by relative exposure, wards by their share" "Because radar rarely flags built-up cells, only 92 of the 395,492 buildings fall in the absolute High or Very high classes. So I ranked buildings instead: the top 10 percent, 39,354 buildings, are called most exposed. Kurla, L ward, has 29 percent of its buildings in this group, Worli, G slash S, has 21 percent. These are relative terrain exposure, not counts of flooded buildings."
    Add-Pic $s "$F\fig_wards.png" 0.5 1.4 7.2 3.6 "Share of each ward's buildings in the most exposed 10 percent" | Out-Null
    Add-Txt $s 0.5 5.2 7.2 1.8 "Only 92 of 395,492 buildings sit in absolute High or Very high cells (radar blind spot), so the top 10 % (39,354) are called most exposed. This is relative terrain exposure, not a count of flooded buildings." 16 0 $TXT 1 | Out-Null
    $tbl = @( @("Ward", "Buildings", "Most exposed (%)", "Severity"), @("L (Kurla)", "24,451", "29.1", "Very high"), @("G/S (Worli)", "10,924", "20.9", "Very high"), @("M/W (Chembur)", "15,534", "16.3", "High"), @("S (Bhandup)", "22,695", "11.7", "High"), @("H/E (Bandra E)", "17,612", "11.3", "High"), @("Mumbai average", "395,492", "10.0", "-") )
    Add-Tbl $s 8.0 1.5 $tbl @(1.75, 1.0, 1.15, 0.95) 13 0.38 "Top five wards by share of most exposed buildings" | Out-Null
    Add-Card $s 8.0 4.55 1.15 1.0 "2" "Very high" 'F2B8B5' 'A50F15' 24 12 2 3 | Out-Null
    Add-Card $s 9.3 4.55 1.15 1.0 "6" "High" 'F8C9BC' 'DE2D26' 24 12 2 3 | Out-Null
    Add-Card $s 10.6 4.55 1.15 1.0 "8" "Moderate" 'FBD9CC' 'FB6A4A' 24 12 2 3 | Out-Null
    Add-Card $s 11.9 4.55 0.9 1.0 "8" "Low" 'FDE8E0' 'C9593B' 24 12 2 3 | Out-Null
    Add-Txt $s 8.0 5.7 4.85 0.4 "Number of wards in each severity class" 13 0 $GREY 1 | Out-Null

    # ---------------------------------------------------------------- 13 maps
    $s = New-Slide "Maps: ward severity, and rain beside the most exposed buildings" "The left map shows the 39,354 most exposed buildings as dots, coloured by ward severity. The right picture puts the FNO rain and the IMD rain of the same day side by side with the same dots. The dots do not change with rain, because the flood model uses terrain only. The picture shows where heavy rain and exposed buildings meet."
    Add-Pic $s "$I\severity.jpg" 0.5 1.35 3.9 5.2 "QGIS map of ward severity with the most exposed buildings" | Out-Null
    Add-Cap $s 0.5 6.6 3.9 "Most exposed buildings by ward severity" | Out-Null
    Add-Pic $s "$I\rve.jpg" 4.6 1.35 5.8 5.2 "FNO rain and IMD rain on 20 August 2025 with the most exposed buildings" | Out-Null
    Add-Cap $s 4.6 6.6 5.8 "FNO rain (left) and IMD rain (right), 20 Aug 2025" | Out-Null
    Add-Bul $s 10.65 1.6 2.2 5.2 @("Dots are the same on both sides: |the flood model uses terrain only", "FNO gives |1.3 to 2.2 times the IMD rain this day", "Darkest dots: |Kurla (L ward)") 14 | Out-Null

    # ---------------------------------------------------------------- 14 conclusion
    $s = New-Slide "Conclusions, limits and next steps" "To finish: terrain sets the flood map, and the FNO is a good rain model but does not improve a flood model trained on yearly labels. The limits are the radar blind spot, the yearly labels and the modest exact-cell scores. The best next step is one radar label per date, so that rain can matter. Thank you."
    $cw = 3.95; $gap = 0.24
    $cols = @(
        @{ h = "What we found"; col = $NAVY; items = @("Terrain (elevation, roads, coast) sets susceptibility", "FNO beats yesterday's rain (RMSE 26.1 vs 34.4) but adds no skill to the flood map", "1.4 % of land holds 97.5 % of flagged floods", "Kurla (L) and Worli (G/S) wards rank highest") },
        @{ h = "Limits"; col = $ORANGE; items = @("Radar misses flooding between buildings (1.7 % of flagged cells)", "One label per monsoon: only 36 rain combinations", "F1 on unseen places about 0.2; memory rule wins at exact cells", "Results are relative exposure, not flooded buildings") },
        @{ h = "Next steps"; col = '2E8B57'; items = @("One Sentinel-1 label per radar date, so rain can matter", "Add BMC flood spots or the 2005 extent as labels and checks", "Fix FNO overshoot; add drainage, tide and building type for loss") }
    )
    for ($k = 0; $k -lt 3; $k++) {
        $x = 0.5 + $k * ($cw + $gap)
        $hd = $s.Shapes.AddShape(5, (P $x), (P 1.5), (P $cw), (P 0.6)); $hd.Adjustments.Item(1) = 0.2
        $hd.Fill.ForeColor.RGB = (C $cols[$k].col); $hd.Line.Visible = 0; $hd.Shadow.Visible = 0
        $hd.TextFrame.TextRange.Text = $cols[$k].h; $hd.TextFrame.TextRange.Font.Name = 'Calibri'; $hd.TextFrame.TextRange.Font.Size = 20; $hd.TextFrame.TextRange.Font.Bold = -1
        $hd.TextFrame.TextRange.Font.Color.RGB = (C 'FFFFFF'); $hd.TextFrame.TextRange.ParagraphFormat.Alignment = 2; $hd.TextFrame.VerticalAnchor = 3
        $bg = $s.Shapes.AddShape(5, (P $x), (P 2.25), (P $cw), (P 4.7)); $bg.Adjustments.Item(1) = 0.04
        $bg.Fill.ForeColor.RGB = (C $TINT); $bg.Line.Visible = 0; $bg.Shadow.Visible = 0
        Add-Bul $s ($x + 0.2) 2.5 ($cw - 0.4) 4.3 $cols[$k].items 19 | Out-Null
    }

    $pres.SaveAs($Pptx)
    if (Test-Path $PngDir) { Remove-Item "$PngDir\*" -Force }
    New-Item -ItemType Directory -Force -Path $PngDir | Out-Null
    $pres.Export($PngDir, "PNG", 1600, 900)
    $pres.SaveCopyAs($Pdf, 32)
    "slides: " + $pres.Slides.Count
    $pres.Close()
} catch {
    "FAIL: " + $_.Exception.Message + " at " + $_.InvocationInfo.ScriptLineNumber
    $_.InvocationInfo.Line
    $_.ScriptStackTrace
} finally {
    if ($app) { try { $app.Quit() } catch {} }
    Start-Sleep 2
    $after = @(Get-Process POWERPNT -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id)
    $mine = $after | Where-Object { $before -notcontains $_ }
    foreach ($p in $mine) { Stop-Process -Id $p -ErrorAction SilentlyContinue }
}

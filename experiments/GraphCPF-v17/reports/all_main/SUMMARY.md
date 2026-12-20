# GraphCPF V17

Locked primary `m35_w050_r100_e08`. 72 directed tasks, five final runs per task. Equal task weights.
All configurations were sealed before scoring. Exploratory ranking is for development only.
Pre means before the unchanged V3 prior shift. H is the rounded external DisRFM-H reference.
Source completion and shuffled-class comparisons use matched settings for the locked primary only.

|Method|Role|ACC|AUC|NLL|ΔH|ΔV3|Δpre ACC|Δpre AUC|Wins vs V3|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|source_ce|control|71.412|73.428|0.5880|-1.971|+0.126|-0.139|+0.030|38|
|src_completion|control|71.401|73.430|0.5881|-1.982|+0.115|-0.115|+0.032|39|
|shuffled_classes|control|71.360|73.425|0.5884|-2.023|+0.074|-0.188|+0.027|39|
|m35_w050_r100_e08|primary|71.323|73.401|0.5888|-2.060|+0.037|-0.211|+0.003|39|
|stacked_sota_v3|control|71.286|73.398|0.5878|-2.097|+0.000|+0.000|+0.000|0|

## Primary by shift and dataset

|Shift|Dataset|V17|ΔH|ΔV3|Δsource completion|Δshuffled|
|---|---|---:|---:|---:|---:|---:|
|node|Mutagenicity|73.959|-0.771|-0.275|-0.031|-0.052|
|node|NCI1|70.834|+0.344|+0.357|+0.010|+0.002|
|node|PROTEINS|67.402|-8.278|+0.312|-0.360|-0.066|
|edge|Mutagenicity|73.042|-1.278|-0.472|-0.065|-0.052|
|edge|NCI1|69.624|-0.076|+0.113|+0.011|+0.006|
|edge|PROTEINS|73.077|-2.303|+0.185|-0.036|-0.060|

## PROTEINS primary

|Shift|Direction|ACC|ΔV3|Δpre ACC|Δpre AUC|
|---|---|---:|---:|---:|---:|
|node|0->1|72.878|+0.000|+0.000|-0.056|
|node|0->2|65.827|-0.288|-0.288|-0.173|
|node|0->3|76.344|-0.645|+0.358|-0.261|
|node|1->0|73.597|-0.863|-0.863|-0.261|
|node|1->2|64.748|+0.288|+0.288|-0.015|
|node|1->3|35.699|+0.789|+0.789|-0.362|
|node|2->0|75.899|-0.288|-0.288|+0.616|
|node|2->1|66.547|-0.432|-0.432|-0.163|
|node|2->3|73.548|+0.358|+0.143|-0.004|
|node|3->0|60.432|+0.863|-5.683|-0.554|
|node|3->1|72.662|+1.727|-0.072|+0.110|
|node|3->2|70.647|+2.230|-0.504|+0.069|
|edge|0->1|73.094|+0.216|+0.216|-0.103|
|edge|0->2|66.259|-0.072|-0.072|+0.029|
|edge|0->3|75.699|+0.000|-0.215|-0.066|
|edge|1->0|84.604|+0.000|+0.000|+0.163|
|edge|1->2|65.180|-0.072|-0.072|-0.019|
|edge|1->3|68.530|+0.287|-0.215|-0.404|
|edge|2->0|84.892|-0.576|-0.576|+0.002|
|edge|2->1|71.511|+0.504|+0.504|+0.102|
|edge|2->3|72.545|+2.007|+0.932|+0.742|
|edge|3->0|77.626|-0.719|-0.719|+0.088|
|edge|3->1|70.360|+0.791|-2.230|+0.103|
|edge|3->2|66.619|-0.144|-0.144|+0.062|

## Direct A, source-refit classifier before any V3 fusion

|Shift|Dataset|ACC|AUC|ΔACC vs V3|ΔAUC vs V3|ΔAUC vs source completion|
|---|---|---:|---:|---:|---:|---:|
|node|Mutagenicity|73.539|80.362|+0.020|+0.394|-0.010|
|node|NCI1|68.577|71.460|+0.002|+0.014|+0.000|
|node|PROTEINS|66.306|67.183|-0.006|-0.018|-0.011|
|edge|Mutagenicity|72.789|79.654|-0.021|+0.237|-0.027|
|edge|NCI1|67.539|70.299|-0.052|-0.069|-0.001|
|edge|PROTEINS|72.170|67.907|+0.012|+0.036|-0.008|

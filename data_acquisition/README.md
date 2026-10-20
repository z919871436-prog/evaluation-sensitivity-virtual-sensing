# Acquisition and preprocessing

No downloads are performed by quick validation. Use original source URLs in `config/task_registry.csv`. Do not mirror raw datasets. Check the source licence first. Source hashes identify the historical acquired/selected artifact; they are not necessarily hashes of the current repository download. Task-view hashes bind the exact frozen task used in the study.

The source-family registry is a lineage registry, not a claim of 24 independent datasets.

## F001 â€” Appliance energy
- Original source: https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction
- Target: `Appliances`; predictors: `T1;RH_1;T2;RH_2;T3;RH_3`; nominal interval: 600.0 seconds.
- Historical selected artifact: `uci_374_sample.csv`; SHA-256: `df49e914acd72504f1109bd9fdb4a6970cb0effc8c7e977c92f95295af350e24`.
- Expected task-view SHA-256: `32b46e41615bf6d69180a3a4107fe629f8f52d91d1a710f9596f6295e8ff6251`.
- Access class: PUBLIC_REDISTRIBUTABLE. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## F002 â€” Occupancy COâ‚‚
- Original source: https://archive.ics.uci.edu/dataset/357/occupancy+detection
- Target: `CO2`; predictors: `Temperature;Humidity;Light`; nominal interval: 60.0 seconds.
- Historical selected artifact: `uci_357_sample.csv`; SHA-256: `3648f2aa7026c24b1fcf69f463a696898a37949046aabf2db4e263e2769b9530`.
- Expected task-view SHA-256: `f51d032b1fa819a760b3f43431bcd76a804af2e089881a4b37d4b79fddf12a78`.
- Access class: PUBLIC_REDISTRIBUTABLE. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## F003 â€” SML indoor temperature
- Original source: https://archive.ics.uci.edu/dataset/274/sml2010
- Target: `Temperature_Comedor_Sensor`; predictors: `Humedad_Comedor_Sensor;Lighting_Comedor_Sensor;CO2_Comedor_Sensor;Temperature_Exterior_Sensor`; nominal interval: 900.0 seconds.
- Historical selected artifact: `sml_zip.source`; SHA-256: `c270da7bca968dba4c117c3580b56d49a5031afea5cbf483951aa21f174545fa`.
- Expected task-view SHA-256: `9303e87c38e8cf443b0adf1016893a7342ccda297a84f4a154677d22d05cdc1f`.
- Access class: PUBLIC_REDISTRIBUTABLE. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## F006 â€” Beijing PMâ‚‚.â‚…
- Original source: https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data
- Target: `pm2.5`; predictors: `DEWP;TEMP;PRES;cbwd`; nominal interval: 3600.0 seconds.
- Historical selected artifact: `uci_381_sample.csv`; SHA-256: `670a47f8c76eb5de5936354a4c5de70ce5d5da76e2483c9df3884030aded8016`.
- Expected task-view SHA-256: `4dc49b7f5fbc9a1239ed1a6371c5284116ec9590d9decd879697dae31bbbebd5`.
- Access class: PUBLIC_REDISTRIBUTABLE. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## F007 â€” Tetouan power
- Original source: https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city
- Target: `Zone 1 Power Consumption`; predictors: `Temperature;Humidity;Wind Speed;general diffuse flows;diffuse flows`; nominal interval: 600.0 seconds.
- Historical selected artifact: `uci_849_sample.csv`; SHA-256: `ca8b2f30cf07dd872cb7f2aa45dac110ee38dbe5fc5910a6ff4bcc530dae3a40`.
- Expected task-view SHA-256: `23938a1b251953c24dc371d75f0dc25779a01a1509defc9b75c9d0048cf9e0d5`.
- Access class: PUBLIC_REDISTRIBUTABLE. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## F010 â€” MetroPT oil temperature
- Original source: https://archive.ics.uci.edu/dataset/791/metropt+3+dataset
- Target: `Oil_temperature`; predictors: `TP2;TP3;Motor_current;Reservoirs`; nominal interval: 10.0 seconds.
- Historical selected artifact: `metro_full.raw`; SHA-256: `aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a`.
- Expected task-view SHA-256: `e296ce8cfbb8cf4f045c8ee2642828d5610578a812c71a684f47c179387f24b5`.
- Access class: PUBLIC_REDISTRIBUTABLE. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## F019 â€” Jena temperature
- Original source: https://www.bgc-jena.mpg.de/wetter/weather_data.html
- Target: `T (degC)`; predictors: `p (mbar);wv (m/s);wd (deg);SWDR (W/mÂ²);rain (mm)`; nominal interval: 600.0 seconds.
- Historical selected artifact: `jena_2023a.zip`; SHA-256: `83fc9b310df75b43248f80e602e2edc6876bc197b9f4fcae16fbe72cceff1518`.
- Expected task-view SHA-256: `dba350bb7e92e5094591947b1a1753f5c313dd7b1bcb047bbe64a1da5e4631f6`.
- Access class: PUBLIC_LINK_ONLY. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## F021 â€” USCRN soil
- Original source: https://www.ncei.noaa.gov/access/crn/products.html
- Target: `soil`; predictors: `temp;solar;RH`; nominal interval: 3600.0 seconds.
- Historical selected artifact: `noaa_station.source`; SHA-256: `c7f2d879419fa1b2d27cc6cf950d07794d1618465adb31c82f44071d17620183`.
- Expected task-view SHA-256: `f041ebe1a9c0f6041a069db54bf6dd4c3c3f70443ddfd71eacadc755f3189e76`.
- Access class: PUBLIC_LINK_ONLY. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## F023 â€” IDEAL temperature
- Original source: https://doi.org/10.7488/ds/2836
- Target: `temperature`; predictors: `humidity`; nominal interval: 12.0 seconds.
- Historical selected artifact: `ideal_rooms.member + ideal_humidity.member`; SHA-256: `SEE_ACQUISITION_DEPENDENCIES`.
- Expected task-view SHA-256: `f23f919dd49c729e50fdfcad227e4c1177b4c75b21d96f6bd7202f09ddac80d5`.
- Access class: RESTRICTED. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## F024 â€” Eawag turbidity
- Original source: https://doi.org/10.25678/000D3C
- Target: `turbimax_turbidity_fnu`; predictors: `scan_temperature_degc;cs2_flow_l_s`; nominal interval: 120.0 seconds.
- Historical selected artifact: `three extracted Eawag sensor CSVs`; SHA-256: `SEE_ACQUISITION_DEPENDENCIES`.
- Expected task-view SHA-256: `ea111787a9b508df1828a44a3d31a53d41db45be9abf997f0d16b8ffce01e7db`.
- Access class: UNCERTAIN. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## F025 â€” Potomac water pH
- Original source: https://waterservices.usgs.gov/nwis/iv/
- Target: `00400`; predictors: `00010;00095;00300`; nominal interval: 900.0 seconds.
- Historical selected artifact: `F048_usgs.source`; SHA-256: `98912690fe4a54999953828ef865203937cbc0c1fd06fced95a19d3bf1b3fbbe`.
- Expected task-view SHA-256: `65460374a24bc57e0bad72ebd052b30db31bd3438adcfb26ad1071cc8aeeb637`.
- Access class: UNCERTAIN. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## F031 â€” Wind-farm SCADA
- Original source: https://zenodo.org/records/16807551
- Target: `Power (kW)`; predictors: `Wind speed (m/s)`; nominal interval: 600.0 seconds.
- Historical selected artifact: `kelmarsh_2016.raw`; SHA-256: `4e8a73aeb823aeb21a2c7829f14434e44eea523f1d7f9be0177ff1b76e3ded27`.
- Expected task-view SHA-256: `92ea842556ca0fcd464256c4e2b514e0aedc353b0caed52887d11a29eb387664`.
- Access class: PUBLIC_REDISTRIBUTABLE. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## F037 â€” SmartSMEAR temperature
- Original source: https://smear.avaa.csc.fi/
- Target: `KUM_META.t`; predictors: `KUM_META.rh;KUM_META.p;KUM_META.ws`; nominal interval: 60.0 seconds.
- Historical selected artifact: `smear_record.source`; SHA-256: `9a6ddc44549bac72880843b948e0d93006c9185e4837c29b8f23987599544424`.
- Expected task-view SHA-256: `f378fabd012044ca93fe8e4627cbca36005121f6ff5ce9f7c35350b08324c236`.
- Access class: PUBLIC_LINK_ONLY. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## F040 â€” COSMOS-UK soil moisture
- Original source: https://doi.org/10.5285/dde10e2b-ee1a-4b2b-a247-176db2f7bb31
- Target: `tdt1_vwc`; predictors: `ta;pa;swin;rh`; nominal interval: 1800.0 seconds.
- Historical selected artifact: `cosmos_COSMOS_UK_ALIC1_30M_202301010000_202401010000.csv`; SHA-256: `70b37e416c8aef171c0b34dd2c7bc08e5b31485ecf26fa3c19c14d36574dba57`.
- Expected task-view SHA-256: `15f156e2ac35fd1d227d11e2b70a25183420fe7ad2928cbb72f8af01866a7f8e`.
- Access class: PUBLIC_REDISTRIBUTABLE. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## F049 â€” Thames water pH
- Original source: https://doi.org/10.5285/703af27b-ce8c-44e0-ac20-b46e391a64ef
- Target: `Field_pH`; predictors: `Water_Temperature (oC);Conductivity_(ÂµS/cm)`; nominal interval: 604800.0 seconds.
- Historical selected artifact: `F049_complete.zip`; SHA-256: `23c601c1f95436a644baa2b05b3eda6259237849196ef1b84b2fb129368054ce`.
- Expected task-view SHA-256: `2b227420ed78057237d2cde69fef6e6dcdd74af6d23ca4c4d3a49d8368f7aec2`.
- Access class: PUBLIC_REDISTRIBUTABLE. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## F058 â€” Carouge soil moisture
- Original source: https://zenodo.org/records/7875006
- Target: `water_SOIL`; predictors: `temp_SOIL;conduct_SOIL`; nominal interval: 1200.0 seconds.
- Historical selected artifact: `F058_raw.source`; SHA-256: `4fbf7087a64b12ead6497e4667ca68ab4566481ea6b178d470a541126b732990`.
- Expected task-view SHA-256: `2ef509b75a043097f14e4a1248f2df523e6ea35ddb9572dbb22bd577a3407cc9`.
- Access class: UNCERTAIN. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## F059 â€” Tomato soil temperature
- Original source: https://zenodo.org/records/17217565
- Target: `åœŸå£¤æ¸©åº¦`; predictors: `ç©ºæ°”æ¸©åº¦;ç›¸å¯¹æ¹¿åº¦`; nominal interval: 1800.0 seconds.
- Historical selected artifact: `F059_raw.csv; horti_selected.json`; SHA-256: `SEE_ACQUISITION_DEPENDENCIES`.
- Expected task-view SHA-256: `af1e2da5e52a53f6c5842cb771f2f1ca65a19f79de479c7a4b1b59a50b012fdd`.
- Access class: PUBLIC_LINK_ONLY. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## N001 â€” Elder-home temperature
- Original source: https://archive.ics.uci.edu/dataset/799/single+elder+home+monitoring+gas+and+position
- Target: `temperature`; predictors: `MOX1;MOX2;MOX3;MOX4`; nominal interval: 20 seconds.
- Historical selected artifact: `N001.pkl`; SHA-256: `615c22d87f14b3d405662b7dd6066c19af5145e163abdaebdf6b6fabace7c4d8`.
- Expected task-view SHA-256: `615c22d87f14b3d405662b7dd6066c19af5145e163abdaebdf6b6fabace7c4d8`.
- Access class: PUBLIC_REDISTRIBUTABLE. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## N003 â€” Condat solar temperature
- Original source: https://zenodo.org/records/18800051
- Target: `T_out_SF_East (TT140.8)`; predictors: `T_in_SF (TT140.6);Solar_Flow_rate (FT110.1);Solar_GTI_irradiation_1 (SS175.2);T_outdoor_2 (TT140.5)`; nominal interval: 60 seconds.
- Historical selected artifact: `N003.pkl`; SHA-256: `dabde6add60c896defce43479e2c52512272ae675f89512039d636c1ff436aa3`.
- Expected task-view SHA-256: `24a92457d35f35f0853880ebfbba644a07346f979aa48f5e120c3cb2782fa3e7`.
- Access class: UNCERTAIN. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## N004 â€” Arta soil moisture
- Original source: https://zenodo.org/records/21703750
- Target: `soil-moisture-10cm`; predictors: `air-temperature;relative-humidity;rainfall`; nominal interval: 600 seconds.
- Historical selected artifact: `N004.pkl`; SHA-256: `7e36d2f3fa2f1f49633079345d436f8e04b75c024a34da12340d53762fb91382`.
- Expected task-view SHA-256: `7e36d2f3fa2f1f49633079345d436f8e04b75c024a34da12340d53762fb91382`.
- Access class: UNCERTAIN. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## N005 â€” Cook Farm soil temperature
- Original source: https://agdatacommons.nal.usda.gov/articles/dataset/24852273
- Target: `T_30cm`; predictors: `T_60cm;T_90cm`; nominal interval: 3600 seconds.
- Historical selected artifact: `N005.pkl`; SHA-256: `7bfdcef8da0ba718f0a93e62c3a05ceea96856691910d7677eafffc81999db94`.
- Expected task-view SHA-256: `7bfdcef8da0ba718f0a93e62c3a05ceea96856691910d7677eafffc81999db94`.
- Access class: UNCERTAIN. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## N006 â€” Johnston Draw soil moisture
- Original source: https://agdatacommons.nal.usda.gov/articles/dataset/25233283
- Target: `s_m_5`; predictors: `s_m_20;s_m_50`; nominal interval: 3600 seconds.
- Historical selected artifact: `N006.pkl`; SHA-256: `122743c8b07dc1bde73a1d40fafcd43c69dd07b5f9f7ad05bfd4e2cd26e9f17f`.
- Expected task-view SHA-256: `122743c8b07dc1bde73a1d40fafcd43c69dd07b5f9f7ad05bfd4e2cd26e9f17f`.
- Access class: UNCERTAIN. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## N007 â€” CIM marine oxygen
- Original source: https://doi.pangaea.de/10.1594/PANGAEA.989649
- Target: `DO [ml/l]`; predictors: `Temp [Â°C];Cond [mS/cm]`; nominal interval: 600 seconds.
- Historical selected artifact: `N007.pkl`; SHA-256: `7b14e26ae154017bee6720279614019637912db5a2c26e23e3fcdee0cc8fa626`.
- Expected task-view SHA-256: `7b14e26ae154017bee6720279614019637912db5a2c26e23e3fcdee0cc8fa626`.
- Access class: PUBLIC_REDISTRIBUTABLE. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

## N008 â€” Matschertal temperature
- Original source: https://doi.pangaea.de/10.1594/PANGAEA.964700
- Target: `B1_T_raw`; predictors: `B3_T_raw;P2_T_raw`; nominal interval: 900 seconds.
- Historical selected artifact: `N008.pkl`; SHA-256: `4f742a60d2657add5b12b69681814ad0fde14e5c06796ae6fb5c7e36351a62f2`.
- Expected task-view SHA-256: `c46aba602d8d108d3b79bab4d7c535833839d59488c906f7fbcfd7a9964ef445`.
- Access class: PUBLIC_REDISTRIBUTABLE. Acquire the exact release and selected record described by the adapter; changing dates/sites/units is not a reproduction.
- Preprocessing authority: `src/acquisition/harden.py`, `harden_new.py`, `prepare_feasibility.py` for F families; `ingest.py` and `config/sd02_task_specification.json` for N families. The final task specification overrides display labels. F025 code 00400 is preserved; the frozen figure display registry contains 400 and is not an executable schema.

The Eawag task joins three sensor CSVs; Horti reads the selected horticulture record and selection metadata. Their composite input identities are in the adapters and frozen task-view hashes rather than a misleading single raw-file hash. The seven selected N-family direct URLs and hashes are in sd02_download_manifest.csv. Public-source acquisitions and adapter staging have not been rerun as part of release preparation. Some sources may require registration or updated provider access procedures.
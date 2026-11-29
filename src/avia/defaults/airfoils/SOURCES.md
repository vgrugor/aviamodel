# Джерела координат профілів

Координати — з бази UIUC Airfoil Coordinates Database (Michael Selig, University of
Illinois at Urbana-Champaign), https://m-selig.ae.illinois.edu/ads/coord_database.html
(файл: `https://m-selig.ae.illinois.edu/ads/coord/<назва>.dat`). Файли збережено без змін;
програма нормалізує їх під час читання (`airfoil.io`).

| Файл | Профіль | Товщина | Для чого | Завантажено |
|---|---|---|---|---|
| ag35–ag38.dat | Drela AG35–AG38 | 7–8.7 % | тонкі профілі малих планерів (наборне крило) | раніше |
| sd7037.dat | Selig/Donovan SD7037 | 9.2 % | термічні планери | раніше |
| sd7062.dat | Selig/Donovan SD7062 | 14.0 % | товстий для малих Re (крило з XPS) | 2026-11-29 |
| e205.dat | Eppler E205 | 10.5 % | планери, малі Re | 2026-11-29 |
| e214.dat | Eppler E214 | 11.1 % | планери, малі Re | 2026-11-29 |
| clarky.dat | Clark Y (формат Lednicer) | 11.7 % | класичний плоскодонний | 2026-11-29 |
| s3021.dat | Selig S3021 | 9.5 % | планери, малі Re | 2026-11-29 |
| sd7032.dat | Selig/Donovan SD7032 | 10.0 % | планери, малі Re | 2026-11-29 |
| e387.dat | Eppler E387 | 9.1 % | еталон малих Re (є продувки) | 2026-11-29 |
| s4083.dat | Selig S4083 | 8.0 % | дуже малі Re | 2026-11-29 |
| mh32.dat | Hepperle MH32 | 8.7 % | малі планери | 2026-11-29 |

Перелік для підбору профілю — задача `.scratch/airfoil-search/issues/01`.

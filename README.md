# Meteo Locale — previsioni iper-locali per Roma e il Lazio

Previsioni di temperatura, umidità e vento **punto per punto** sul Lazio, fino a 48 ore.
Il sistema parte dalle previsioni dei modelli meteorologici e le corregge con le osservazioni reali
delle stazioni sul territorio, per cogliere i microclimi che una griglia larga chilometri non vede:
l'isola di calore del centro, la brezza di Ostia, le inversioni notturne nelle valli.

- **Mappa live:** <https://filippopetto-maker.github.io/meteo_locale/>
  (temperatura, umidità e vento, ora per ora fino a +48 h, con scheda per ogni luogo e vista 3D)
- **Dashboard dei risultati:** <https://filippopetto-maker.github.io/meteo_locale/dashboard.html>
  (previsto contro osservato per stazione, errore per anticipo da 1 a 48 h)

## Risultati

Le previsioni corrette sono in produzione dal **31/10/2026** e si aggiornano ogni ora. Oggi uniscono due modelli:
**M2**, che corregge ogni stazione, e **M3**, una rete neurale che lavora su tutta la griglia del Lazio.
Errore medio assoluto sulle stazioni, anticipi da 1 a 48 ore, 15–24 dicembre 2026:

| Grandezza | Modello globale grezzo (ECMWF IFS) | Meteo Locale (M2 + M3) |
|:--|--:|--:|
| Temperatura | 1,71 °C | **0,68 °C** |
| Umidità relativa | 7,3 punti | **3,5 punti** |

L'errore recente, stazione per stazione, è nella dashboard.

## Come funziona, in breve

1. Ogni 30 minuti si raccolgono le osservazioni delle stazioni e si controlla la loro qualità.
2. Ogni ora si scarica l'ultima corsa del modello globale e M2 applica la correzione locale
   appresa dallo storico, per ogni stazione e per ogni ora fino a +48 h.
3. Due volte al giorno M3 calcola la sua previsione. Sulle stazioni temperatura e umidità sono la media con M2;
   il vento resta di M2. Se M3 manca, resta M2.
4. Per la mappa si corregge ogni cella del Lazio, partendo da ICON-2I (2,2 km) e dal terreno, e la si aggancia
   alle stazioni vicine. Poi il sito statico si ripubblica da solo.

## In sviluppo

Previsione di pioggia e temporali, dal radar per le prime ore e dai modelli fino a 48 ore. È in prova e non è ancora
sul sito.

## Stack a costo zero

GitHub Actions (calcolo programmato), GitHub Pages (sito), Supabase (database PostgreSQL),
Python con LightGBM e reti neurali, Leaflet, MapLibre e Chart.js nel browser. Nessun server da mantenere.

Questo repository contiene solo il codice operativo e il sito. Modelli, dati, addestramento
e sperimentazione non sono pubblici.

## Dati e attribuzioni

- Previsioni e dati marini: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0), con dati di
  [ECMWF](https://www.ecmwf.int/) e dei servizi meteorologici nazionali, fra cui ICON-2I di
  [ItaliaMeteo](https://www.agenziaitaliameteo.it/) e ARPAE
- Osservazioni: stazioni [Netatmo](https://weathermap.netatmo.com/) e METAR aeroportuali
  (Iowa Environmental Mesonet)
- Radar sulla mappa: [Protezione Civile, Radar-DPC](https://dpc-radar.readthedocs.io/it/latest/), immagini elaborate sotto
  licenza [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.it)
- Mappa di base: © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors,
  © [CARTO](https://carto.com/attributions); nella vista 3D [OpenFreeMap](https://openfreemap.org/) e rilievo
  [Copernicus](https://dataspace.copernicus.eu/) GLO-90
- Satellite: [EUMETSAT](https://www.eumetsat.int/)

## Diritti

© 2026 Filippo Turco. Tutti i diritti riservati.

Questo repository è pubblico solo per la lettura di questo README e per far funzionare la mappa
e la dashboard, liberamente consultabili. Nessuna licenza è concessa sul codice: non è consentito
copiarlo, modificarlo, distribuirlo o usarlo, in tutto o in parte, senza autorizzazione scritta.

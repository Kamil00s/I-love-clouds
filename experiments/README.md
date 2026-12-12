# SkyClass-Versuche und Beiträge

Das Team hat die Versuche gesteuert und die öffentlichen Ergebnisse zurückgemeldet. OpenAI Codex hat auf dieser Grundlage die gekennzeichneten Skripte, Notebooks und die Dokumentation ab „Preprocessing“ in der [Projektübersicht](../README.md) erstellt. Die Kommentare in den Dateien nennen übernommene Beiträge gesondert.

| Versuch | Fragestellung und Herkunft |
| --- | --- |
| [Vorverarbeitung](../preprocessing.ipynb) | Wie sehen die gespeicherten RGB-Bilder aus? Das Skript erhält die vorgegebenen Datensplits. |
| 01–06 | Wie gut funktionieren klassische Modelle mit Farbe, Textur und verschiedenen Auflösungen? Für die Gruppierung ähnlicher Bilder übernimmt Codex zwei Funktionen aus Selinas Baseline. |
| 07–09 | Wie wirken sich Kamerarand, Masken und helle Bildbereiche aus? Helle Pixel können auch zu Wolken gehören. |
| 10–13 | Wie schneiden ein Netz auf vorberechneten Merkmalen und ein selbst trainiertes Residual-CNN ab? |
| 14 | Sami schrieb die Bildansichten und Handmerkmale. Codex passte die Merkmalsextraktion an und schrieb den Vergleich und die Trainingsanbindung unter `src/sami/`. |
| 15–19 | Wie verändern DINOv2-Variante, Bildansichten, RGB-Auflösung und Gewichtung die Vorhersagen? |
| 20–21 | Wie wirken sich 448 Pixel und gemischte Auflösungen aus? Versuch 20 nutzt DINOv2 Small. Der separate SigLIP-Versuch blieb unvollständig. |
| [22](../src/team22.py) | Codex kombinierte die gespeicherten Teamvorhersagen von Selina und Sami mit Versuch 20. Das Skript liest die Teamdaten aus Git-Commit `e7a00b4`. |

## Ergebnisse lesen

Unter `results/` liegen lokale Auswertungen und gespeicherte Vorhersagen. Die CSV-Dateien unter `submissions/` enthalten Vorhersagen für die ungelabelten Bilder. Nur das Wettbewerbsportal bewertet die versteckten Labels. Lokale Macro-F1-Werte und öffentliche Scores beziehen sich auf unterschiedliche Bilder.

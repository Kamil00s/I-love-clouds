# Beste Abgabe (Stand 12.12.2026, 18:16)

`beste_abgabe.csv`: bisher höchster Validierungs-Score des Teams aus diesem Branch.

Rezept: Mittel aus 11 Stimmen (DINOv2-Proben RGB/Kontrast bei 224 und RGB bei 448, ConvNeXt-S je Filter RGB/Kontrast/Blau-Rot,
ConvNeXt-S 448 Seed 1, Swin-T 448, DINOv2-B-Proben bei 448, fine-tuntes DINOv2-B aus runs/ft_dinov2b).
Liegen die zwei besten Klassen der Mischung näher als 0.28 beieinander, entscheidet der Reihe nach
CNN-Kontrast, CNN-Blau-Rot, das fine-tunte DINOv2-B (das erste, das selbst sicher ist).
Code: experiments/kombinationen.py. Die Kette wurde auch anhand der Val-Rangliste ausgewählt, der Testwert kann darunter liegen.

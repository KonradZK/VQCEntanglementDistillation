# Destylacja splątania z obwodem wariacyjnym warunkowanym wiekiem par

Projekt na przedmiot Quantum Machine Learning (UAM). Sprawdzamy, czy wariacyjny obwód
destylacji 2 → 1, który zna wiek obu par Bella, daje więcej tajnego klucza niż BBPSSW,
DEJMPS i obwód wyuczony bez tej informacji, gdy pary psują się w pamięci kwantowej.

Plan projektu (pytania badawcze, model, metody, harmonogram, prezentacja) jest w osobnym
dokumencie; ten plik opisuje kod i to, jak odtworzyć wyniki.

## Szybki start

```bash
pip install -r requirements.txt        # torch, pennylane, qiskit, ...
python -m pytest                       # 18 testów, ok. 5 s
cd experiments
python e0_sanity.py                    # bramka G1: symulator vs wzory analityczne
python e1_rq1_reproduce_dejmps.py --quick   # każdy skrypt ma tryb --quick (kilka minut)
python plots.py                        # results/*.csv -> figures/*.png
```

Pełne przebiegi (5 seedów) zajmują łącznie ok. 40 minut na 2 rdzeniach CPU. Wszystkie
skrypty przyjmują `--seeds N`.

## Struktura

```text
src/distill/
├── linalg.py            batchowane macierze gęstości, bramki, ślad częściowy, Rot jak w PennyLane
├── noise.py             stany Bella, stan po generacji (Werner / z_bias), pamięć T1/T2, szum bramek
├── scenario.py          parametry łącza, wiek pary ~ Geom(p_gen) * tau, dokładny rozkład wieku
├── simulate.py          jedna runda 2 -> 1: rotacje, lokalne CNOT, pomiar, postselekcja (strażnik LOCC)
├── metrics.py           F, F_best, Q_X, Q_Z, r = 1 - h(Q_X) - h(Q_Z), K = p * max(r,0) / pary
├── train.py             trening (Adam, wyżarzanie beta), multistart, ewaluacja dokładna
└── protocols/
    ├── baselines.py     M0 brak destylacji, M1 BBPSSW, M2/M3 DEJMPS, M3c DEJMPS z progiem wieku
    └── vqc.py           M4 StaticVQC, M5 HyperVQC (hipersieć + uczony próg), BinnedVQC
experiments/             e0 ... e6, plots.py, common.py
tests/                   test_core.py, test_pennylane_crosscheck.py
results/, figures/       wyniki CSV i wykresy (generowane)
```

## Najważniejsze decyzje projektowe

- **Dokładna symulacja zamiast strzałów.** Wszystko liczymy na macierzach gęstości 16×16
  (torch, complex128). Gradienty są dokładne, wyniki powtarzalne, a ewaluacja po rozkładzie
  wieku to dokładna suma, nie próbkowanie.
- **Własny symulator, sprawdzony niezależnie.** Test `test_pennylane_crosscheck.py` porównuje
  stan przed pomiarem z PennyLane `default.mixed` (zgodność 1e-10). Testy porównują też
  BBPSSW i DEJMPS ze wzorami analitycznymi (zgodność 1e-15).
- **LOCC wymuszone w kodzie.** `local_cnot` odmawia bramki między węzłami.
- **Metryka: bity tajnego klucza na wygenerowaną parę (K).** Karze zarówno niską wierność,
  jak i rzadki sukces. Wierność liczymy do najbliższego stanu Bella, bo lokalna korekcja
  Pauliego nic nie kosztuje.
- **Uczciwe porównanie z decyzją o odrzuceniu.** Obwód lokalny nie potrafi „wyłączyć” CNOT,
  więc nie umie dokładnie odrzucić starej pary. Dlatego M5 ma, tak jak ręczna polityka M3c,
  jawną opcję odrzucenia: uczony próg wieku `sigmoid(s (x − c))`. Wcześniejsza wersja z wolnym
  wyjściem sieci wpadała w minimum „zawsze odrzucaj”.
- **Trening.** Koszt `−E[p · softplus_β(r) / 2]`; β rośnie od 3 do 30, bo przy ostrym β gradient
  znika tam, gdzie klucz jest zerowy. Multistart z punktów: DEJMPS, „Z-check” (bez rotacji),
  losowy. Najlepszy start wybierany jest na osobnej próbce wieku.

## Eksperymenty

| Skrypt | Pytanie | Co robi |
| --- | --- | --- |
| `e0_sanity.py` | bramka G1 | symulator vs wzory BBPSSW/DEJMPS |
| `e1_rq1_reproduce_dejmps.py` | RQ1 | VQC z losowych kątów vs DEJMPS (Werner, wiek 0) |
| `e2_rq2_memory_noise.py` | RQ2 | K w funkcji wieku; 4 reżimy szumu |
| `e3_rq3_value_of_age.py` | RQ3 | E[K] w funkcji p_gen (wiek ~ Geom) |
| `e4_rq4_regime_map.py` | RQ4 | mapa T2/τ × p_gen: kto wygrywa |
| `e5_gate_noise.py` | odporność | szum bramek i pomiaru p_g = p_m |
| `e6_tuna17.py` | RQ5 | obwody Qiskit; lokalnie Aer, sprzęt po podpięciu backendu |

## Wyniki

Po uruchomieniu wszystkich skryptów `python summarize.py` zapisuje odpowiedzi na RQ1–RQ5 z liczbami do `results/summary.md`. W paczce są już gotowe wyniki E0, E1 i E4 (F0 = 0,85); E2, E3, E4 (F0 = 0,9), E5 i E6 trzeba przeliczyć (ok. 40 min CPU łącznie).

## Uruchomienie na Tuna-17

`e6_tuna17.py` buduje obwody w Qiskit (16 kombinacji błędów Pauliego × 2 bazy pomiaru)
i domyślnie wykonuje je na lokalnym symulatorze Aer. Żeby użyć prawdziwego sprzętu, podmień
funkcję `get_backend()` na backend Quantum Inspire (pakiet `quantuminspire`, wymaga konta
i tokenu). Ta ścieżka nie była testowana na sprzęcie. Wejścia są przybliżone twirlingiem
Pauliego (stany diagonalne w bazie Bella); skrypt wypisuje też wynik dokładny dla tego
przybliżenia, więc różnica pokazuje wprost wpływ szumu sprzętu.

## Ograniczenia

- Ansatz ma jedną warstwę CNOT i stałą regułę akceptacji (zgodne wyniki). Wyuczona akceptacja
  z korekcją Pauliego to naturalne rozszerzenie.
- Jedna runda 2 → 1; brak destylacji wielorundowej i harmonogramowania wielu pamięci.
- Klucz liczony asymptotycznie (BBM92), bez efektów skończonej liczby par.

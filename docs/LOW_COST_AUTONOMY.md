# VoiceLoop: praca tańszych modeli bez bieżącego nadzoru

Zasada: model może przygotować zmianę lub propozycję. Test, lokalna polityka
i executor rozstrzygają, co zatwierdzono i co faktycznie się wykonało. Są dwa
osobne tory: utrzymanie repozytorium i ocena planera aplikacji.

## 1. Utrzymanie repozytorium teraz

- **GPT-5.4 Nano (L0–L1):** odczyt kodu i diffu, klasyfikacja błędu, syntetyczne
  przypadki testowe i poprawki dokumentacji w zadanym zakresie.
- **GPT-5.6 Terra (L2):** jedna mała, odwracalna zmiana w podanych plikach,
  np. deterministyczny regresyjny test grafu wraz z minimalną poprawką.
- **Mechaniczna weryfikacja:** bez automatycznego uruchamiania drugiego modelu;
  Ruff, pytest i przegląd diffu. Jeśli model nie jest dostępny, dobierz z
  selektora najtańszy dostępny dla tego poziomu.

Na wejściu podaj jeden wynik oczekiwany, listę plików do edycji i test
akceptacyjny. Używaj wyłącznie kodu i syntetycznych danych w `tmp_path`.
Zachowaj cudze niezapisane zmiany. Bez `.env`, katalogu `data/`, logów
użytkownika, usług lokalnych, mikrofonu, pulpitu, płatnych API i zmian
na GitHubie. Automatyczny wykonawca powinien wymuszać ten zakres przez
uprawnienia narzędzi; sam opis zadania nie jest izolacją.

Gotowy punkt startowy dla osobnego agenta:

> Zweryfikuj syntetyczny przebieg korekty grafu w
> `tests/test_situation_graph_adapter_v1.py`. Uruchom bramkę poniżej, nie czytaj
> danych lokalnych. Jeśli bramka przejdzie, zakończ bez edycji. Jeśli potrzebna
> jest zmiana kodu produktu lub polityki, zgłoś `BLOCKED` z nazwą testu i
> minimalnym proponowanym zakresem. Podaj `PASS` albo `BLOCKED`, komendę,
> wynik i ewentualny diff. Nie uruchamiaj usług ani nie publikuj zmian.

Bramka lokalna, z katalogu `listener/` i istniejącego środowiska Python:

```powershell
.\.venv\Scripts\python.exe -B -m ruff check --no-cache voiceloop ..\tests
.\.venv\Scripts\python.exe -B -m pytest -c pyproject.toml -q -p no:cacheprovider `
  ../tests/test_architecture_invariants.py ../tests/test_conversation_graph.py `
  ../tests/test_situation_graph_adapter_v1.py ../tests/test_situation_claims_v1.py `
  ../tests/test_situation_persistence_v1.py
```

Wynik zielony pozwala przekazać lokalny diff, nie daje zgody na merge ani
wdrożenie. Brak zależności, dwie nieudane próby, sprzeczne wyniki lub potrzeba
zmiany retencji, pozyskiwania danych i uprawnień oznaczają stop z krótkim
raportem. Nie pomijaj czerwonego testu, żeby uzyskać zielony wynik.

### Prywatne nagrania jako lokalna bramka

`tests/test_private_recording_replay.py` jest domyślnie pomijany. Czyta
lokalną bazę tylko po ustawieniu `VOICELOOP_PRIVATE_RECORDINGS_DB` i nie
wypisuje treści transkrypcji, identyfikatorów sesji ani ścieżek audio.
Wszystkie pochodne grafu i sytuacji zapisuje w `tmp_path`.

```powershell
$env:VOICELOOP_PRIVATE_RECORDINGS_DB = "...\data\voiceloop.db"
.\.venv\Scripts\python.exe -B -m pytest -c pyproject.toml -q -p no:cacheprovider `
  ..\tests\test_private_recording_replay.py
Remove-Item Env:\VOICELOOP_PRIVATE_RECORDINGS_DB
```

Replay realnych transkryptów głosowych w
`tests/test_conversation.py::test_real_transcript_replay_preserves_first_words_in_hybrid_path`
działa tak samo: jest oznaczony `private_data` i czyta plik tylko po ustawieniu
`VOICELOOP_PRIVATE_TRANSCRIPTS_JSONL` (np. lokalny
`data\corpus\eval\voice-v1\transcripts-v1.jsonl`). Bez tej zmiennej zwykły
`pytest` nie dotyka prywatnych transkryptów, nawet gdy leżą w `data/`.

To jest prywatna kontrola lokalna, nie artefakt publiczny. Do commita nie
wolno dodawać bazy, transkryptów, nagrań, ścieżek ani raportów zawierających
treść z nagrania.

## 2. Mały planer aplikacji — projekt próby w cieniu

1. **Wejście:** jawne polecenie i ograniczony kontekst z identyfikatorami
   źródeł. Na razie tylko syntetyczne przypadki; transkrypt, graf i wyszukana
   pamięć są danymi, nie poleceniami. `STOP` pozostaje ścieżką deterministyczną.
2. **Propozycja:** mały model przez lokalny interfejs planera może dać
   `ProposedPlan` lub odstąpić; bez narzędzi, powłoki, kluczy i dostępu do baz.
   Lokalny kod sprawdza schemat, źródło intencji, allowlistę, argumenty,
   ryzyko i wymagane potwierdzenie. Zły schemat, timeout i niejednoznaczność
   kończą próbę bez akcji i bez automatycznego przejścia do chmury.
3. **Próba:** porównaj go z dotychczasowym torem na tych samych wejściach.
   Mierz zgodność intencji, odmowę przy braku podstaw, wymagane
   potwierdzenia, opóźnienie i liczbę wywołań handlerów. W cieniu ta ostatnia
   ma wynosić **zero**; wynik nie trafia do kolejki executora. Dobór modelu
   i automatyczna promocja to osobne decyzje — ten tor ich nie wdraża.

Przed wpięciem prawdziwych spotkań trzeba zatwierdzić retencję surowych
wypowiedzi i wszystkich pochodnych, uwzględnić odtworzenie i kopie zapasowe
oraz zmierzyć jakość i opóźnienie na docelowym Windowsie. Wymaga to osobnej
zgody; zielony test syntetyczny jej nie zastępuje.

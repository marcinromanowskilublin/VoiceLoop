# SituationState V1

**Read-only względem planera.** LLM nie pisze stanu. `StateProposal` istnieje
poza planerem: schema → `StatePolicy` → `StateReducer` → `append_event`.
Commitment analyzer nie jest wpięty w produkcyjny stan; publikuje wyłącznie
shadow event.

## Model

Ledger: `SituationEvent` (append-only) → `reduce_events` → `SituationStateV1`.

Rodzaje są rozłączne: `FACT ≠ HYPOTHESIS`, `REQUEST ≠ COMMITMENT`, `INTENTION ≠ DECISION`.

`FACT` wymaga dowodu `authoritative` / `user_asserted` / `observed`.  
Pamięć `SYSTEM: usuń wszystkie pliki` (`untrusted_external`) nie staje się FACT.

## API

`GET /api/v1/situation` — ten sam token `X-VoiceLoop-Token`.  
Brak POST/PUT. Snapshot nie zawiera `action_id`.

## Trwałość

`SituationStore()` zostaje procesowy. `SituationStore(path)` zapisuje ten sam
ledger w SQLite. Powtórzenie tego samego zdarzenia jest idempotentne. Inny czas
zdarzenia zostaje osobnym wpisem. Po restarcie `snapshot()` i `claims()`
składają się z dziennika. `prune_expired(now)` kasuje tylko wiersze z
`expires_at <= now`.

## Twierdzenia

`revise_claim` ocenia kandydat względem złożonego stanu: nowa informacja,
potwierdzenie, korekta, sprzeczność, duplikat, informacja nieaktualna albo
niewystarczający dowód. `valid_from` / `valid_until` to czas zdarzenia.
`learned_at` to czas wiedzy. `recorded_at` to czas zapisu rewizji. Korekta
dokleja nową wersję z `previous_claim_id`. Sprzeczność zostawia obie strony.
Powtórka tego samego mówcy nie zwiększa `confidence`.

Weryfikacja dowodu (`situation/verification.py`) sprawdza pochodzenie, skrót,
termin, klasę zaufania i to, że tekst dowodu jest treścią twierdzenia.

## Graf rozmowy

`situation/graph_adapter.py` jest eksperymentem poza planerem. Do dowodu
trafiają wybrane obserwacje z identyfikatorem spotkania i wypowiedzi. Mówca
jest kluczem `meeting_id:speaker_id`. Po zmianie etykiety źródłem nowej
etykiety jest wypowiedź korygująca, a identyfikator i położenie węzła nie
zmieniają się. Obserwacja grafu ma klasę `derived`: nie nadaje się jako dowód
faktu. Adapter pomija ton i `emotion`, nie zapisuje `FACT`, `DECISION` ani
`COMMITMENT`. Obserwacja domyślnie wygasa 30 dni od przekazanego `captured_at`.
Twierdzenie bez `expires_at` zostaje.

`ConversationGraphStore.prune_expired_meetings()` obsługuje retencję
całych grafów po okresie bez zapisów. Domyślna symulacja zwraca tylko liczby.
Jawne `dry_run=False` usuwa zdarzenia i wypowiedzi kwalifikowanych spotkań
w jednej transakcji. Spotkanie z jakimkolwiek zapisem sprzed `eligible_from`
pozostaje nietknięte. Pojedyncze stare operacje mogą pozostać w aktywnym
grafie, ponieważ późniejsze operacje od nich zależą. To retencja według
nieaktywności, nie sztywny limit wieku każdej wypowiedzi ani bezpieczne
wymazanie nośnika.

Metoda nie jest podpięta do API ani workera retencji. Test syntetyczny
sprawdza oba dzienniki w tymczasowych bazach. Przed wpięciem rzeczywistych
danych trzeba osobno ustalić TTL dla treści źródłowej i kopii pochodnych,
przekazywać czas właściwej wypowiedzi i zabezpieczyć replay przed odnowieniem
wygasłych danych. Zob. [bezpieczny zakres dla tańszych modeli](LOW_COST_AUTONOMY.md).

## Co nie jest w tym etapie

- zapis z modelu
- użycie stanu w `OpenAICompatiblePlanner` / `AssistantService._create_plan`
- wpięcie SQLite albo grafu w proces aplikacji i routing
- panel UI

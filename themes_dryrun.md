# IJF26 Theme Analysis — Trockenlauf

**Stand:** 8. Mai 2026 · **Sample:** 10 von 143 EN-Sessions (random, seed=42)
**Pipeline:** OpenAI `text-embedding-3-large` (1024 dim) → HDBSCAN (leaf, min_cluster_size=5) → UMAP 2D

## Kennzahlen

| Metrik | Wert |
|---|---|
| Statements segmentiert | 464 |
| Cluster gefunden | 12 |
| Noise | 313 (67 %) |
| Davon **cross-session** (≥ 2 Sessions) | 3 |
| Davon Cross-Session **inhaltlich relevant** | 2 |

## Sessions im Sample

1. Drawn journalism: new storytelling in high-tension areas
2. AI-assisted gender-based violence
3. Journalists as community stewards
4. Independent journalism in Israel in times of war
5. How to turn investigative articles into a blockbuster documentary?
6. Freedom under siege: the new frontlines in the global war on the press
7. Cybersecurity for journalists
8. Wikipedia under siege
9. Building your own brand: risks and opportunities
10. The fake human industry: inside disinformation-as-a-service

---

## Cross-Session-Themen (Semafor-Style)

### Theme 1 — Narrative warfare: disinformation as autocratic infrastructure
**6 Statements · 2 Sessions** (Freedom under siege, The fake human industry)

Maria Ressa und der Forscher der „fake human industry"-Session verbinden zwei Befunde, die zusammenpassen: Plattform-Architektur belohnt synthetische Inhalte, und ein industrialisierter Avatar-Markt produziert sie auf Bestellung.

> „74% of the world now lives under autocratic rule. We are electing these illiberal leaders democratically. […] Lies spread six times faster. Without truth, you can't have trust. […] We can't have a shared reality."
> — *Freedom under siege*, [8:00]

> „This is now actually a tool that is used [for] influence discussions, monitor and gather data in real time and avoid exposure. So you use now avatars for what they call digital humans."
> — *The fake human industry*, [28:50]

> „It's a free speech issue in the sense where it dilutes our free speech. […] Facebook controls all the data, right? So all the research is based on like two data sets that Twitter released in 2018."
> — *The fake human industry*, [23:03]

### Theme 2 — Visual storytelling als Reichweiten-Hebel für Investigatives
**10 Statements · 2 Sessions** (Drawn journalism, Blockbuster documentary)

Beide Sessions berichten denselben Mechanismus: investigative Recherchen erreichen erst über Doku-Film bzw. Graphic Novel ein Mainstream-Publikum, das Text-Reportagen nicht mehr erreichen.

> „4.2 million views on YouTube … we are talking about a country of less than 10 million. […] Documentaries that only premiere at festivals reach like some 10,000 views and this is a huge difference."
> — *Blockbuster documentary*, [8:36]

> „I wanted to collect all the information that I could not bring into this documentary and make a graphic novel […] to reach a wider audience because I'm sure that the young persons or the non-specialists […] would not necessarily watch this documentary. But with a graphic novel, you can use the sense of humor."
> — *Drawn journalism*, [34:42]

### ⚠ False Positive — Q&A-Moderationsfloskeln
**5 Statements · 4 Sessions**

Cluster 0 sammelt „Who's got the microphone? Tell us your name." über Sessions hinweg. Das ist YouTube-Caption-Boilerplate, kein Inhalt. **Muss vor dem Embedding gefiltert werden** (siehe Empfehlungen).

---

## Per-Session-Themen (für `summary`-Feld)

Die folgenden Cluster sind je nur in einer Session — bei 10 zufälligen Sessions erwartbar. Sie eignen sich als Stoff für die Per-Session-Summary, nicht als Konferenz-Theme.

| Session | Theme | Substanz |
|---|---|---|
| Wikipedia under siege | AI scraping zerstört Wikipedia-Sustainability | „65% of our most resource-intense traffic is actually coming from bots." |
| AI-assisted gender-based violence | Online-Gewalt gegen Journalistinnen verdoppelt sich | „Über 5 Jahre hat sich offline-harm aus online-violence mehr als verdoppelt." |
| Freedom under siege | Autokraten-Playbook gegen Presse | Steuer-Klagen → Inhaftierung → Tötung |
| Community stewards | „Community" ≠ „Audience" ≠ „Engagement" | Begriffliche Klärung als Voraussetzung |
| Independent journalism Israel | Local Call als einziges hebräisches Medium mit Gaza-Stimmen | „Nobody else did it in Hebrew." |
| Cybersecurity journalists | Source protection via Geräte-Trennung | Linux-Workstations für Source-Kontakt |
| Fake human industry | Avatar-Farmen sind „realer als meine Mutter" | $150k + 16 Programmierer = funktionierende Persona-Fabrik |
| Building your own brand | „Personal Branding" ist gegendert | Begriff für Frauen, „Entrepreneurship" für Männer |

---

## Output-Artefakte

- `dryrun_clusters.json` — alle 12 Cluster mit Top-Statements, Centroid-Similarity, Session-Linkbacks
- `dryrun_clusters.html` — interaktiver 2D-UMAP-Plot zum Hovern

---

## Erkenntnisse für den Vollscale-Lauf (191 Sessions)

**Was funktioniert:**
- Embedding-Qualität ist gut (Cluster 6 + 7 inhaltlich kohärent)
- Speaker-Wechsel-Erkennung via `>>` als Statement-Grenze trägt
- Centroid-Ranking liefert lesbare Top-Quotes

**Was vor dem Vollscale geändert werden sollte:**

1. **Boilerplate-Filter**: Vor dem Embedding regex-basiert ausschließen:
   - „Who's got the microphone", „tell us your name", „one more question", „we're between you and lunch", „let's open up to questions"
   - Workshop-Eröffnungen: „my name is …, I'm chair of …" (lange Self-Intros)
   - Schätzung: spart 10–20 % Statements, eliminiert den False-Positive-Cluster

2. **HDBSCAN re-tunen für 191 Sessions**: bei ~10× mehr Statements (~5–8k) eher `min_cluster_size=10`, `min_samples=5`, `cluster_selection_method=eom` (zurück zur konservativeren Variante). Cross-Session-Cluster werden dort dominieren.

3. **Anthropic-API-Key besorgen**: Bei 191 Sessions ist manuelles Cluster-Labeling nicht skalierbar. Mit Haiku 4.5 für Cluster-Labels + Opus 4.7 für Theme-Kuration ≈ 5 USD geschätzt.

4. **Speaker-Liste pro Session scrapen**: Die IJF-Programmseite listet die Speaker — Statements selbst sind nicht diarisiert, aber wir können pro Session die Speaker-Liste anhängen. Erweitert die Quote-Belege um Namen.

5. **Mehrsprachige Sessions** (48 von 191 sind nicht-EN): entweder vor dem Embedding via Claude übersetzen, oder zweiter Lauf mit `text-embedding-3-large` (ist mehrsprachig) und prüfen, ob sie sich in dieselben EN-Cluster einmischen.

6. **Per-Session-Summaries**: getrennter Lauf, der pro Session ihre Top-Cluster-Statements + Cluster-Label an Claude gibt → 3-Satz-Summary → zurück ins `summary`-Feld → Notion-Update via existierendem `ijf26_to_notion.py`.

## Vorgeschlagener nächster Schritt

Wenn der Trockenlauf für dich überzeugend ist, mache ich:

(a) **Boilerplate-Filter implementieren** und auf den 10 Sessions re-runnen → kontrollieren, dass der False-Positive-Cluster verschwindet, und
(b) **Vollscale auf alle 143 EN-Sessions** starten (Embedding-Kosten ≈ 1–2 USD).

Den Anthropic-Key für automatisches Labeling kannst du parallel besorgen oder wir labeln auch das manuell, sobald die Cluster da sind.

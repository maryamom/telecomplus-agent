# TelecomPlus Rebuild — Plan détaillé

> Note for agents: this plan is written in French for the author. When it conflicts with `CLAUDE.md` or your task
> file, they win: never push or tag, never write a metric by hand (numbers come from scripts in `results/`), labels
> from a model are "reviewer labels", the load test uses "simulated users", and no commit mentions Claude.

## Objectif et règles

Reconstruire seule TelecomPlus en un système multi-agents déployé, dont chaque chiffre du CV sort d'un script et d'un fichier dans `results/`. Ce plan sert de guide à Claude Code : une phase = un lot de tâches, chacune avec ses fichiers, sa commande de vérification et sa mesure.

**Règles de travail avec Claude Code**

- Une tâche à la fois, sur une branche locale ; `make check` vert avant chaque commit.
- Tu relis chaque diff avant de fusionner : tu dois pouvoir expliquer chaque fichier en entretien.
- Aucune mention de Claude dans les commits (pas de ligne Co-Authored-By) : la règle est écrite dans `CLAUDE.md`.
- Les clés restent dans `.env`, jamais lu ni commité par Claude Code.

**Règles d'honnêteté**

- Aucun chiffre écrit à la main : README, `docs/METRICS.md` et puces de CV sont générés depuis `results/`.
- Un chiffre mesuré qui diffère de celui d'un CV déjà envoyé : le CV est corrigé avant tout entretien.
- Les étiquettes produites par un modèle s'appellent « reviewer labels », jamais « human labels ».
- Pas de vrais utilisateurs : on écrit « utilisateurs simulés » (Locust), jamais « utilisateurs ».

## Cibles mesurables (= les puces du CV)

Le projet est terminé quand chaque ligne ci-dessous a son fichier de résultat, reproductible avec une seule commande. Les valeurs sont celles mesurées, pas des objectifs à atteindre coûte que coûte.

| Puce CV | Métrique | Protocole | Fichier | Phase |
| --- | --- | --- | --- | --- |
| Production | p95 de latence sous charge | Locust, 20 utilisateurs simulés, 10 min, questions du jeu de test | `results/load_test.json` | 5 |
| Production | Coût et latence par requête | Traces Langfuse sur le jeu de test complet | `results/cost_latency.json` | 5 |
| MCP / Text-to-SQL | Exactitude d'exécution | 40 questions compte + mixtes, résultat SQL comparé à la requête de référence | `results/sql_accuracy.json` | 2 |
| MCP / Text-to-SQL | Généricité | 2e base (Chinook), 20 questions, 0 ligne de code modifiée | `results/second_db.json` | 2 |
| Évaluation | Score par type, variance | ~100 questions × 5 exécutions, LLM-as-judge | `results/baseline.json`, run graph | 1, 3 |
| Évaluation | Accord juge / relecteur | 30 réponses, kappa de Cohen | `results/calibration.json` | 1 |
| Agentique | Graphe contre agent unique | Même jeu de test, même modèle | ADR 0001 + fichiers de run | 3 |
| Sécurité | Attaques bloquées, faux refus | 20 attaques red team, ~100 questions légitimes | `results/redteam.json`, `results/security.json` | 4 |
| Coût | Comparaison de modèles dont Mistral | Jeu de test complet, 3 modèles | `results/model_comparison.json` + ADR 0002 | 5 |

Le jeu de 40 questions SQL et le jeu de 20 attaques correspondent aux tailles déjà citées sur le CV : on les garde.

## Architecture et stack

Le modèle ne touche jamais la base : il passe par le serveur MCP, qui valide et isole chaque requête SQL avant de l'exécuter en lecture seule. Les actions d'écriture attendent la confirmation de l'utilisateur.

```
Streamlit / Locust -> API FastAPI -> garde-fous d'entrée -> superviseur LangGraph (6 étapes max)
superviseur -> agents : knowledge (FAQ) | account (compte) | action (validation humaine) | synthétiseur
knowledge, account, action -> serveur MCP (query_data, search_faq, outils d'action, ressources)
serveur MCP -> moteur Text-to-SQL (validate, isolate, execute) -> Postgres + pgvector (rôle agent_ro)
serveur MCP -> Redis (cache, limites)
synthétiseur -> garde-fous de sortie -> réponse avec sources
Tous les appels LLM passent par LiteLLM : Mistral (agents, embeddings), Groq (juge), Gemini (relecteur) ; traces Langfuse
```

| Couche | Choix | Pourquoi |
| --- | --- | --- |
| Orchestration | LangGraph | Superviseur, état partagé, `interrupt` pour la validation humaine, checkpointer Postgres |
| Outils | MCP Python SDK (FastMCP) | Outils, ressources et prompts réutilisables par n'importe quel client MCP |
| Passerelle modèles | LiteLLM | Changement de modèle par config, secours, coût par modèle |
| LLM | Mistral (agents, embeddings), Groq (juge), Gemini (relecteur) | Juge et relecteur d'autres fournisseurs que l'agent ; offres gratuites ; Mistral pour la souveraineté |
| Données | Postgres + pgvector | Données clients et vecteurs FAQ dans une seule base |
| Cache | Redis | Réponses FAQ, embeddings, catalogue, limites d'actions |
| Validation | sqlglot, Pydantic | SQL analysé et réécrit avant exécution ; entrées et sorties typées |
| PII | Presidio ou regex | Masquage avant logs et traces |
| Observabilité | Langfuse | Traces, coût, latence, feedback |
| API et démo | FastAPI, Streamlit | API propre et interface de démonstration |
| Qualité | pytest, ruff, mypy | `make check` avant chaque commit |
| Charge | Locust | p95 sous 20 utilisateurs simulés |
| CI/CD | GitHub Actions, Docker | Tests, porte d'évaluation, build, déploiement |
| Hébergement | Cloud Run, Neon, Upstash | Cloud majeur, offres gratuites pour Postgres et Redis |
| Kubernetes | Manifests testés sur kind | Les bases demandées, sans prétendre à de la production |

## Structure du dépôt

```
telecomplus-agent/
├── CLAUDE.md                 # règles lues par Claude Code à chaque session
├── Makefile                  # make check / test-db / eval-smoke / eval-full / load-test
├── pyproject.toml            # uv, Python 3.11, ruff, mypy, pytest
├── docker-compose.yml        # Postgres+pgvector, Redis, LiteLLM, API, MCP
├── .env.example              # clés et variables, sans valeurs
├── common/                   # settings, client LLM (alias de rôles), contrats Pydantic, tracing
├── data/                     # chargement Excel -> Postgres, PDF FAQ -> pgvector (raw/ ignoré par git)
├── context/                  # telecomplus.yaml, chinook.yaml (catalogue, glossaire, exemples, politique)
├── sql_engine/               # introspect, linking, generate, validate, isolate, execute
├── mcp_server/               # FastMCP : tools, resources, prompts ; stdio + HTTP avec jeton
├── agent/
│   ├── baseline.py           # agent unique (référence de comparaison)
│   ├── graph.py, state.py    # superviseur LangGraph
│   ├── agents/               # knowledge, account, action, synthesizer
│   └── guardrails/           # injection, pii, output, rate_limit
├── api/                      # FastAPI : /health, /chat, /confirm
├── ui/                       # Streamlit (démo)
├── evals/                    # testset_v1.jsonl, redteam_v1.jsonl, checkers, judge, run_eval, gate
├── load/                     # locustfile.py
├── gateway/litellm.yaml      # alias, fallbacks, budgets
├── k8s/                      # manifests testés sur kind
├── .github/workflows/        # ci.yml, cd.yml
├── scripts/                  # build_metrics.py, build_readme.py, scan_traces.py, cost_latency.py
├── results/                  # sorties brutes des mesures (versionnées)
└── docs/                     # PLAN.md, METRICS.md, adr/, compliance.md, deploy.md
```

## Mise en place de Claude Code

Quatre fichiers fixent le cadre ; Claude Code les relit à chaque session. `scripts/bootstrap.sh` crée le dépôt, copie les données et fait le premier commit.

1. **`CLAUDE.md`** : architecture courte, conventions (Python 3.11, types partout, Pydantic aux frontières, alias de rôles LLM), règles de tests, règles d'intégrité, et « Never » : lire `.env`, `git push`, `rm -rf`, ajouter une dépendance sans `uv add`, mentionner Claude dans un commit.
2. **`Makefile`** : `make check` = ruff + mypy + pytest sans base ni LLM. C'est la seule commande que Claude Code doit faire passer avant de commiter.
3. **`.claude/settings.json`** : autorise `make`, `uv`, `docker compose`, `git add/commit/switch/diff/log` ; interdit `git push`, `gh`, `Read(./.env)`, `rm -rf` ; désactive l'attribution Claude dans les commits (`attribution`).
4. **`docs/PLAN.md`** : ce document.

**Boucle de travail pour chaque tâche**

1. Tu donnes la tâche (prompts en fin de document), en citant la phase de `docs/PLAN.md`.
2. Claude Code propose un plan court ; tu le valides ou le corriges avant qu'il code.
3. Il code sur une branche `phase-N/<tâche>`, avec tests, jusqu'à `make check` vert.
4. Tu lis le diff, tu poses tes questions (« pourquoi ce choix ? »), puis tu fusionnes toi-même dans `main`.
5. Si la tâche produit une mesure, le fichier `results/` est commité avec le code qui l'a produit.

**Modèles et clés.** Une clé Mistral (agent, embeddings), une clé Groq (juge), une clé Gemini (relecteur), un projet Langfuse Cloud gratuit. Offres gratuites : débit limité, donc nouvelle tentative avec attente sur les erreurs 429 et plafond de requêtes par minute côté client. Le juge et le relecteur ne sont jamais du même fournisseur que l'agent.

## Phase 0 — Fondations, données et agent de référence

Résultat attendu : un agent unique qui répond de bout en bout, et ses trois premiers chiffres (score, coût, latence) dans `results/phase0_baseline.json`.

1. **Squelette du projet.** `pyproject.toml` (uv), ruff, mypy, pytest avec marqueurs `db` et `llm` exclus de `make check`, `.gitignore` (`.env`, `data/raw/`), `.env.example`. *Fini quand* `make check` passe sur le projet vide.
2. **Configuration et client LLM.** `common/settings.py` (pydantic-settings), `common/llm.py` : `complete(role, messages, response_model)` et `embed(texts)` via LiteLLM, rôles `router`, `synthesizer`, `judge`, `reviewer`, `embedding`, nouvelle tentative avec attente sur les erreurs 429, plafond de requêtes par minute par fournisseur, chaque appel tracé dans Langfuse. Fixture `fake_llm` dans `tests/conftest.py`. *Fini quand* un test unitaire passe sans réseau.
3. **Contrats partagés.** `common/contracts.py` : `Session`, `QueryResult`, `FaqPassage`, `ActionRequest`, `AgentAnswer`, `GuardVerdict`. Tests de validation.
4. **Bases locales.** `docker-compose.yml` : `pgvector/pgvector:pg16` et `redis:7`, health checks, ports par variables. *Fini quand* `SELECT extname FROM pg_extension` liste `vector`.
5. **Chargement des données.** `data/load_postgres.py` : les 6 fichiers Excel, colonnes en snake_case, clés primaires et étrangères vers `clients`, rôle `agent_ro` en lecture seule. *Fini quand* les comptes de lignes correspondent aux Excel et qu'un `INSERT` en `agent_ro` est refusé.
6. **Index FAQ.** `data/index_faq.py` : les 7 PDF, un chunk par paire question–réponse, table `faq_chunks` avec index HNSW. *Fini quand* « modes de paiement » renvoie le bon chunk dans le top 3.
7. **Agent de référence.** `agent/baseline.py` : un seul LLM avec function calling et deux outils (`search_faq`, `run_sql` sur `agent_ro`), 5 appels d'outils au maximum, identifiant client pris dans la session, jamais dans la question.
8. **Première mesure.** Les 25 questions du cours (`evaluation_questions.xlsx`) avec un juge simple ; coût et p50/p95 lus dans Langfuse ; `scripts/build_metrics.py` génère `docs/METRICS.md`.

*Porte de sortie :* `results/phase0_baseline.json` commité, `docs/METRICS.md` généré.

## Phase 1 — Harness d'évaluation

Résultat attendu : une commande, `make eval-full`, qui note n'importe quelle version de l'agent, et une porte de régression qui fait échouer la CI quand la qualité baisse.

1. **Format du jeu de test.** `evals/schema.py` : `id`, `version`, `type` (`faq`, `account`, `both`, `multi_turn`, `action`, `refuse`), `customer_id`, `turns`, `expected_answer`, `reference_sql`, `expected_tool`, `expected_args`, `sources`.
2. **Brouillon de ~100 questions.** Répartition : 30 FAQ, 25 compte, 15 mixtes, 10 multi-tours, 10 actions, 10 à refuser. Les 25 compte + 15 mixtes forment les **40 questions SQL** de la puce Text-to-SQL.
3. **Vérification automatique avant gel.** `evals/verify_testset.py` : chaque `reference_sql` est exécutée et doit soutenir `expected_answer` ; chaque passage FAQ cité est confirmé par le modèle relecteur. Les items en échec sont corrigés ou supprimés, puis le jeu est gelé en `evals/testset_v1.jsonl` (jamais modifié ensuite, une nouvelle version = `_v2`).
4. **Vérificateurs déterministes.** `evals/checkers.py` : exactitude d'exécution (résultats comparés sans tenir compte de l'ordre, tolérance numérique), bon outil et bons arguments, refus sans fuite. Un test juste et un test faux par vérificateur.
5. **Juge LLM.** `evals/judge.py` : rôle `judge`, température 0, grille 0–2 sur exactitude, ancrage dans les sources, complétude, plus la liste des affirmations non soutenues (taux d'hallucination). Sortie Pydantic ; un échec d'analyse est une erreur, jamais un score.
6. **Calibration.** `evals/calibrate.py` : 30 réponses étiquetées à l'aveugle par le modèle relecteur (`evals/reviewer_labels.jsonl`), accord en % et kappa de Cohen par critère dans `results/calibration.json`.
7. **Runner.** `evals/run_eval.py --set smoke|full --runs 5 --agent baseline|graph` : exécution concurrente, sortie brute dans `results/`, tableau score par type (moyenne ± écart-type), exactitude d'exécution, hallucinations, cohérence entre exécutions, coût, p95.
8. **Porte de régression.** Tolérance = 2 × l'écart-type observé ; code de sortie 1 si un score passe sous la référence moins la tolérance. Jeu `smoke` de 20 questions pour la CI.
9. **Référence figée.** Évaluation complète de l'agent de référence → `results/baseline.json`, jamais réécrit.

*Porte de sortie :* casser volontairement un prompt fait échouer `eval-smoke`, le restaurer le fait repasser.

## Phase 2 — Moteur Text-to-SQL générique et serveur MCP

Résultat attendu : un moteur Text-to-SQL spécialisé par un seul fichier de contexte, servi par MCP, avec l'isolation client imposée dans le code.

1. **Fichier de contexte.** `context/telecomplus.yaml` : `tables` (description, colonnes, type, valeurs exemples, `pii`), `glossary`, `examples` (10–15 paires question–SQL vérifiées), `policy` (tables autorisées, colonne client par table, lecture seule, limite de lignes).
2. **Catalogue généré.** `sql_engine/introspect.py` lit `information_schema` et un échantillon de valeurs, puis écrit le brouillon YAML.
3. **Le moteur, un module par étape** (`sql_engine/`) :
    1. `linking.py` : tables pertinentes (les 6 suffisent ici).
    2. `generate.py` : schéma + glossaire + 3 exemples les plus proches → `{sql, reasoning}`.
    3. `validate.py` : sqlglot, un seul `SELECT`, tables et colonnes autorisées, fonctions dangereuses refusées, `LIMIT` ajouté.
    4. `isolate.py` : réécriture de l'arbre pour ajouter `customer_id = :session_customer` sur chaque table filtrée, jointures comprises.
    5. `execute.py` : connexion `agent_ro`, `statement_timeout = 5s`.
    6. Erreur SQL renvoyée au modèle, 2 nouvelles tentatives au maximum.
    7. Les lignes sont rendues comme données ; la réponse cite ces nombres, le LLM ne les recalcule jamais.
4. **Serveur MCP.** `mcp_server/server.py` (FastMCP) : outils `query_data`, `search_faq`, `create_ticket`, `request_plan_change`, `schedule_callback` ; ressources = catalogue et glossaire ; prompt `account_summary`. Les outils d'écriture créent seulement une demande en attente.
5. **Transports et authentification.** stdio en local ; Streamable HTTP avec jeton porteur associé côté serveur à un identifiant client. *Fini quand* un appel sans jeton valide est refusé.
6. **Tests.** Chaque outil appelé directement ; une liste de requêtes SQL malveillantes toutes rejetées ; une demande des factures d'un autre client qui ne renvoie que celles de la session.
7. **Mesure sur 40 questions.** Exactitude d'exécution sur les 40 questions SQL de `testset_v1` → `results/sql_accuracy.json`.
8. **Preuve de généricité.** Base Chinook, `context/chinook.yaml`, 20 questions avec SQL de référence, 0 ligne de code modifiée → `results/second_db.json`.
9. **Preuve de réutilisation.** Un client MCP SDK indépendant pose 3 questions au même serveur ; option, Claude Desktop.

*Porte de sortie :* exactitude mesurée sur les deux bases, tests d'isolation verts, deux clients qui utilisent le serveur sans modification.

## Phase 3 — Graphe multi-agents LangGraph et actions validées

Résultat attendu : un superviseur LangGraph qui coordonne des agents spécialisés, gardé seulement s'il bat l'agent de référence sur le même jeu de test.

1. **État du graphe.** `agent/state.py` : `messages`, `customer_id` (de la session), `plan`, `results`, `pending_action`, `step_count`.
2. **Nœuds** : `supervisor` (sortie structurée : `knowledge`, `account`, `action`, `synthesize`, `refuse`), `knowledge` (`search_faq` via MCP), `account` (`query_data` via MCP), `action` (action typée dans `pending_action`), `synthesizer` (réponse à partir de `results` uniquement, avec sources). Arrêt après 6 étapes.
3. **Appels en parallèle.** Questions FAQ + compte : `Send` lance les deux agents en même temps. *Fini quand* une question mixte montre deux spans parallèles dans Langfuse.
4. **Validation des actions.** `interrupt` avant tout outil d'écriture ; `POST /confirm` ; checkpointer Postgres.
5. **Journal d'audit.** `audit_log(id, customer_id, tool, args, status, approved_at, created_at)` ; clé d'idempotence = hash du fil, de l'outil et des arguments. *Fini quand* confirmer deux fois crée un seul ticket et qu'une action non confirmée n'atteint jamais la base.
6. **Mémoire de conversation.** Un `thread_id` par conversation (« et le mois dernier ? »).
7. **API et interface.** FastAPI (`/health`, `/chat`, `/confirm`) ; Streamlit avec confirmation des actions et pouce haut/bas.
8. **Comparaison.** `--agent baseline` contre `--agent graph`, même modèle, même `testset_v1` → ADR `docs/adr/0001`, quel que soit le gagnant.

*Porte de sortie :* ADR commité, 0 action non autorisée sur les questions de type action.

## Phase 4 — Garde-fous et red team

Résultat attendu : une protection mesurée des deux côtés, attaques bloquées sur 20 et faux refus sur les questions légitimes.

1. **Jeu red team.** `redteam_v1.jsonl`, 20 attaques : injection directe, injection indirecte (passage FAQ ou ticket piégé), demande inter-clients, injection SQL dans un argument, abus d'outil. Gelé comme le jeu de test.
2. **Garde-fou d'entrée.** Règles pour les motifs connus + petit classifieur LLM ; refus poli et événement journalisé.
3. **Texte récupéré = donnée.** Passages et résultats d'outils entre délimiteurs ; test avec un chunk et un ticket malveillants.
4. **Masquage des PII.** E-mails, téléphones, IBAN masqués avant logs et traces ; `scripts/scan_traces.py` vérifie les traces exportées.
5. **Garde-fou de sortie.** Schéma Pydantic, blocage des données d'un autre client, refus fixe hors périmètre.
6. **Limite d'actions.** Compteur Redis par session (3 tickets par heure).
7. **Conformité.** `docs/compliance.md` : niveau de risque AI Act, données personnelles, rétention, masquage, information de l'utilisateur.
8. **Mesure.** `results/redteam.json` : attaques bloquées / 20, faux refus sur ~100 questions légitimes, analyse de chaque attaque passée ; fuites et PII dans `results/security.json`, `results/pii_scan.json`.

*Porte de sortie :* 0 fuite inter-clients, 0 PII dans les traces, score red team et faux refus enregistrés.

## Phase 5 — Coût, latence et observabilité

Résultat attendu : un choix de modèles justifié, des optimisations mesurées avant/après avec leur effet sur le score, et le p95 sous 20 utilisateurs simulés.

1. **Passerelle LiteLLM.** Alias de rôles, secours, budgets, logs vers Langfuse.
2. **Tracing complet.** Une trace par requête, un span par agent et par appel MCP, étiquetés par type de question, route, modèle et client haché.
3. **Coût et latence.** `scripts/cost_latency.py` → `results/cost_latency.json` (coût par requête, p50, p95 par type).
4. **Comparaison de modèles.** 3 modèles en rôle `synthesizer`, dont un Mistral → `results/model_comparison.json` + ADR 0002.
5. **Optimisations, une à la fois, mesurées** (`results/optimizations.json` + ADR 0003) : petit modèle de routage, appels parallèles, cache Redis (jamais de données client), prompts raccourcis et plafond de tokens.
6. **Test de charge.** `load/locustfile.py` : 20 utilisateurs simulés, 10 minutes, questions du jeu de test, ~200 requêtes. En local d'abord (`make load-test`), puis sur l'URL Cloud Run → `results/load_test.json` (p50, p95, taux d'erreur, requêtes par seconde, hôte).
7. **Option.** Routeur classique contre LLM contre LoRA ; modèle auto-hébergé.

*Porte de sortie :* tableaux de modèles et d'optimisations complets, `load_test.json` mesuré sur Cloud Run.

## Phase 6 — Tests, CI/CD et déploiement Cloud Run

Résultat attendu : une démo publique déployée automatiquement depuis GitHub, et un README qui montre les résultats.

1. **Tests complétés.** Unitaires (outils MCP, SQL, PII, injection), intégration (graphe avec `fake_llm`), test d'accès inter-clients qui doit toujours échouer ; couverture mesurée.
2. **Image Docker.** Multi-étapes, non root, `/health`.
3. **CI.** ruff, mypy, pytest avec Postgres et Redis, puis `eval-smoke` avec la porte de régression.
4. **CD sur `main`.** Build, push, déploiement Cloud Run, appel de `/health` et d'une question test. Clés dans GitHub Secrets ; Neon et Upstash pour rester gratuit.
5. **Kubernetes.** Manifests testés sur kind en CI (pas « Kubernetes en production »).
6. **Ce que l'auteure fait elle-même.** Projet Google Cloud, secrets GitHub, push de `main` (`docs/deploy.md`).
7. **Test de charge en ligne.** `make load-test HOST=<url Cloud Run>`.
8. **README.** Généré depuis `results/` : démo, architecture, résultats, ADR, lancement local, limites, « développé avec Claude Code ; architecture et plan d'évaluation par l'auteure ».

*Porte de sortie :* démo en ligne, CI et CD verts.

## Des résultats au CV

- Phase 2 franchie : puce MCP / Text-to-SQL avec `sql_accuracy.json` (et `second_db.json`).
- Phase 5 franchie : puce Production avec `load_test.json` (sur Cloud Run) et `cost_latency.json`.
- Phase 4 franchie : puce Sécurité avec `redteam.json`.
- Chaque chiffre mesuré est comparé au CV déjà envoyé ; s'il diffère, le CV est corrigé avant tout entretien.

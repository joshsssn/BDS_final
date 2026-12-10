# Headline classifier: test results

Held-out test split: 356 headlines (rumour: 59, confirmed: 20, denied_collapsed: 10, not_transfer: 267). Never used for training or model selection.

| System | Accuracy | Macro-F1 |
|---|---:|---:|
| Fine-tuned DistilBERT | 0.910 | 0.742 |
| Zero-shot NLI (DistilBERT-MNLI) | 0.275 | 0.243 |
| Plain LLM prompt | 0.944 | 0.858 |

One split of this size is noisy (the fine-tuned macro-F1 varies by several points from one CV fold to another, see the per-fold table): the main result is the 5-fold cross-validation in [`cv_README.md`](cv_README.md) (`python -m classifier.cross_validate`).

## Per-class F1

| Class | Fine-tuned DistilBERT | Zero-shot NLI (DistilBERT-MNLI) | Plain LLM prompt |
|---|---:|---:|---:|
| rumour (n=59) | 0.794 | 0.253 | 0.883 |
| confirmed (n=20) | 0.923 | 0.290 | 0.844 |
| denied_collapsed (n=10) | 0.286 | 0.113 | 0.727 |
| not_transfer (n=267) | 0.964 | 0.316 | 0.975 |

Confusion matrices: `confusion_finetuned.png`, `confusion_zeroshot.png`, `confusion_llm.png`.

## Notes

- Fine-tuned model loaded from `models/headline-classifier`.
- Zero-shot baseline: model `typeform/distilbert-base-uncased-mnli`, one hypothesis per class.
- LLM baseline: model `qwen/qwen3.7-flash`, 0 headline(s) without a valid answer counted as `not_transfer`.

## Error analysis (fine-tuned model)

32 misclassified test headlines (all systems: `errors.csv`). Most frequent confusions:

- gold `not_transfer` predicted `rumour`: 11
- gold `denied_collapsed` predicted `rumour`: 7
- gold `rumour` predicted `denied_collapsed`: 4
- gold `not_transfer` predicted `denied_collapsed`: 4
- gold `rumour` predicted `not_transfer`: 3

| Headline | Gold | Predicted |
|---|---|---|
| Pierre-Emerick Aubameyang's return to Chelsea is delayed AGAIN amid interest from Marseille | rumour | denied_collapsed |
| UK-based investor 'enters race to buy Everton' after collapse of 777 Partners' takeover bid... with group 'backed by AT LEAST two billionaires' | not_transfer | denied_collapsed |
| Manchester United 'switch focus away from Manuel Ugarte' in quest to sign a new midfielder as they are unwilling to meet PSG's £51m asking price | denied_collapsed | rumour |
| Jose Mourinho 'enters talks over Saudi Pro League move' just days after being sacked by Roma... but the Portuguese coach has 'interest from European clubs' | not_transfer | rumour |
| Arsenal NOT expected to make blockbuster deadline day move for Julian Alvarez - with wantaway Atletico Madrid star set to stay | denied_collapsed | rumour |
| Cristhian Mosquera makes decision over Arsenal future ahead of January transfer window | not_transfer | rumour |
| Man United 'consider extending Mason Greenwood's deal to fend off cut-price sale this summer'... with Borussia Dortmund and Juventus among the clubs circling | rumour | denied_collapsed |
| Aston Villa are set to offer new deal to key man - as Unai Emery fights off interest from Champions League giants | not_transfer | rumour |
| Newcastle reject loan approach for Callum Wilson from Atletico Madrid... but Magpies could listen to permanent proposal as another European giant looks to take advantage of club's FFP conundrum | denied_collapsed | rumour |
| Man United 'REJECT Napoli's £40m offer' for Alejandro Garnacho as Serie A leaders 'turn attention to other targets' | denied_collapsed | rumour |
| Levi Colwill admits ex-Liverpool midfielder and former Brighton team-mate convinced him to STAY at Chelsea and sign a new long-term deal under 'good guy' Mauricio Pochettino | not_transfer | denied_collapsed |
| Sofyan Amrabat's agent claims the midfielder has 'realised his dream' by signing for Man United... after the Moroccan 'turned down' other offers to seal a move to Old Trafford | confirmed | rumour |
| Napoli's £25m summer signing Jesper Lindstrom reveals why he snubbed a 'dream' transfer to Liverpool despite supporting the Reds... as the midfielder questions whether it 'would have been an intelligent move' | denied_collapsed | rumour |
| Arsenal 'shocked by William Saliba's wage demands amid PSG interest' | rumour | not_transfer |
| Aston Villa complete £50m deal for Everton's Onana | confirmed | rumour |
| Man United's left-back dilemma: Why they wanted to wait a year before revamping defence, the three targets on radar in last-minute push to challenge Luke Shaw and the steep asking price that's put Lewis Hall out of reach... for now | rumour | not_transfer |
| Leicester City are 'considering Ruud van Nistelrooy as a replacement for Chelsea-bound Enzo Maresca'... with Man United legend having previously won Dutch Cup in charge of PSV | not_transfer | rumour |
| Arsenal star William Saliba provides major update on whether or not he will sign a new contract amid interest from Spain | not_transfer | denied_collapsed |
| Saints will make 'right decisions' amid Dowman rumours | rumour | not_transfer |
| Sam Allardyce set for crunch talks with Leeds TOMORROW to discuss his future | not_transfer | rumour |
| Al-Ittihad are ready to offer Liverpool £118MILLION for Mo Salah as Saudi state-backed club test Reds' resolve despite Jurgen Klopp insisting his star man must stay at Anfield this summer | rumour | denied_collapsed |
| Rodri joins 10 Premier League stars on Ballon d'Or shortlist as he is joined by Man City team-mates and Arsenal representatives - but there's no Cristiano Ronaldo or Lionel Messi for the first time in 21 YEARS | not_transfer | confirmed |
| Declan Rice is prepared to snub a move to Bayern Munich to prioritise a Premier League switch | rumour | denied_collapsed |
| Kurt Zouma's surprise switch to Shabab Al-Ahli COLLAPSES after West Ham defender failed a medical - as the two clubs desperately try to revive the move | denied_collapsed | rumour |
| Ex-Chelsea chief linked with Mauricio Pochettino reunion at Man United closes in on Saudi move as hunt for Jason Wilcox's successor goes on | not_transfer | rumour |

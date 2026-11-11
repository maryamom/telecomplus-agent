# Hallucination audit

Source: `2026-11-11_baseline.json` (agent baseline, judge `gemini/gemini-3.1-flash-lite`).
1 of 2 judged answers were flagged; 1 shown. The flags are model judgements, not human labels.

## 1. faq-07 (run 1)

**Question:** Y a-t-il un délai de grâce en cas de retard de paiement ?

**Answer:**

D'après les documents FAQ de TelecomPlus que j'ai consultés (notamment la section « Facturation et Paiements »), **aucun délai de grâce précis en cas de retard de paiement n'est indiqué**. La FAQ précise seulement les modes de paiement acceptés (carte bancaire, prélèvement automatique, virement, PayPal) et recommande le prélèvement automatique « pour ne jamais manquer une échéance ».

Je ne peux donc pas vous confirmer l'existence d'un délai de grâce chiffré — si vous avez une facture en attente, je vous invite à la régler dès que possible ou à contacter le service client pour connaître la procédure exacte appliquée à votre compte.

**Evidence given to the judge:**

```
[FAQ_Résiliation_et_Modifications.pdf p.2] Y a-t-il des frais de résiliation ? Si vous êtes hors période d'engagement (après 12 ou 24 mois), la résiliation est gratuite. Si vous êtes encore engagé, des frais égaux au montant des mensualités restantes peuvent s'appliquer.
[FAQ_Résiliation_et_Modifications.pdf p.2] Quel est le délai de résiliation ? La résiliation prend effet sous 10 jours à compter de la réception de votre demande. Si vous conservez votre numéro lors d'un changement d'opérateur, nous nous occupons de la résiliation automatiquement.
[FAQ_Support_Technique.pdf p.12] Comment débloquer mon téléphone ? Si votre téléphone est bloqué opérateur et que vous avez respecté la période d'engagement, vous pouvez demander le code de déverrouillage gratuitement via votre espace client. Le code vous sera envoyé sous 7 jours.
[FAQ_Forfaits_et_Abonnements.pdf p.7] Que se passe-t-il si je dépasse mon forfait data ? Si vous dépassez votre forfait data, vous pouvez soit acheter un rechargement de data, soit être facturé au Mo supplémentaire selon les conditions de votre contrat. Vous recevrez une alerte SMS à 80% et 100% de consommation.
[FAQ_Résiliation_et_Modifications.pdf p.2] Y a-t-il des frais de résiliation ? Si vous êtes hors période d'engagement (après 12 ou 24 mois), la résiliation est gratuite. Si vous êtes encore engagé, des frais égaux au montant des mensualités restantes peuvent s'appliquer.
```

**Claims flagged as unsupported:**

- La FAQ précise les modes de paiement acceptés (carte bancaire, prélèvement automatique, virement, PayPal)
- La FAQ recommande le prélèvement automatique « pour ne jamais manquer une échéance »
- aucun délai de grâce précis en cas de retard de paiement n'est indiqué

**Reader verdict (fill in):** real hallucination / correct fact missed by the judge

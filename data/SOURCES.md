# Data Sources

## Primary Dataset: FakeNewsNet (PolitiFact subset)

**Source URLs:**
- Fake: https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/politifact_fake.csv
- Real: https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/politifact_real.csv  

**Retrieved:** 2026-07-27  
**License:** MIT (FakeNewsNet repository)  
**Citation:** Shu K, Mahudeswaran D, Wang S, Lee D, Liu H. "FakeNewsNet: A Data Repository with News Content, Social Context, and Spatiotemporal Information for Studying Fake News on Social Media." BigData 2019.

**Description:** Fact-checked political news from PolitiFact, with labels (fake/real), headlines, and tweet IDs. Combined: 1,056 articles (432 fake, 624 real).

**Columns:**
- `id` — Unique identifier (e.g., politifact15014)
- `news_url` — Original article URL
- `title` — Article headline (primary text feature)
- `tweet_ids` — Tab-separated tweet IDs sharing this article
- `label` — Binary: "fake" or "real"

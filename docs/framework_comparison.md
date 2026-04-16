# MMM Framework Comparison: PyMC-Marketing vs Google Meridian

**Author:** Terry Manu Hennah  
**Context:** Hargreaves Lansdown -- Senior Marketing Performance and Insights Manager

---

## Why This POC Uses PyMC-Marketing

This proof of concept uses PyMC-Marketing v0.19.1. The choice is deliberate, not arbitrary.

### Practical constraints at POC stage

Google Meridian requires a minimum of 1 GPU with 16GB RAM for practical sampling speed.
Running NUTS (No-U-Turn Sampler) on CPU for a 6-channel model with 2 years of weekly data
takes approximately 8-12 minutes per run. On GPU this reduces to under 60 seconds.
For a portfolio demonstration built without cloud GPU infrastructure, PyMC-Marketing
is the realistic choice.

### Framework capabilities side by side

| Dimension | PyMC-Marketing v0.19.1 | Google Meridian (Jan 2025) |
|---|---|---|
| Inference method | Bayesian NUTS (PyMC) | Bayesian NUTS (JAX/TFP) |
| GPU support | No (CPU only) | Yes (recommended, 16GB+) |
| Per-channel adstock priors | Full control via Prior class | Full control |
| Saturation functions | Logistic, Michaelis-Menten | Hill function |
| Control variables | Yes | Yes |
| Geo-level modelling | Manual implementation | Native, first-class support |
| Yearly seasonality | Via Fourier terms or GP | Via Fourier terms |
| Google Query Volume integration | Manual | Native (organic search intent) |
| YouTube reach/frequency | Manual | Native (impressions vs reach) |
| Incrementality test as prior | Via custom likelihood | Native, agnostic of channel |
| Budget optimisation | Yes (SLSQP/scipy) | Yes |
| Python version requirement | 3.9+ | 3.11-3.13 |
| Open source | Yes (Apache 2.0) | Yes (Apache 2.0) |
| Active development | Yes | Yes |
| Academic grounding | Jin et al. (2017) | Google Research (2024) |

---

## When to Migrate to Meridian at HL

Meridian becomes the stronger production choice when the following conditions are met:

**1. Google spend is dominant**  
Meridian's native integration with Google Query Volume (GQV) provides an unbiased
estimate of paid search incrementality by controlling for organic category demand.
If HL's paid search and YouTube spend represents 40%+ of total media budget,
the accuracy improvement from native GQV integration justifies the migration.

**2. Geo-level data is available**  
Meridian is designed for geo-level modelling, which improves coefficient stability
and enables more granular budget allocation recommendations. If HL has regional
marketing data -- spend and account openings by region or DMA -- Meridian's
geo-level framework will produce materially better outputs.

**3. GPU infrastructure is in place**  
Production Meridian runs require GPU. On Google Cloud, a T4 instance (16GB)
reduces sampling from hours to minutes for large-scale geo models. If HL's
data platform migrates to GCP (natural given GA4 and BigQuery usage), this
becomes a low-friction prerequisite.

**4. BigQuery pipeline is mature**  
Meridian is designed to integrate with Google's Marketing Data Platform and
BigQuery. If HL builds a clean, automated data pipeline in BigQuery covering
media spend, account openings, and control variables, Meridian slots directly
into that architecture with minimal additional engineering.

---

## Recommended Phased Approach

**Phase 1 (Months 1-6):** PyMC-Marketing  
Establish the MMM practice, data governance, and stakeholder trust.
Produce the first channel ROAS estimates and budget scenario outputs.
Validate with geo-split holdouts.

**Phase 2 (Months 6-12):** Run both in parallel  
Once BigQuery data pipeline is stable, run Meridian alongside PyMC-Marketing.
Compare channel ROAS estimates. Where they agree, confidence is high.
Where they diverge, investigate the cause -- usually data quality or prior specification.

**Phase 3 (Year 2+):** Meridian as primary, PyMC-Marketing as challenger  
Meridian becomes the production model for quarterly budget cycles.
PyMC-Marketing continues as the challenger model and for custom modelling
questions that require more flexibility than Meridian's API currently exposes.

---

## Key Academic References

- Jin, Yuxue et al. (2017). "Bayesian methods for media mix modeling with carryover and shape effects." *Google Research.*
- Google Research (2024). "Meridian: A Bayesian Approach to Marketing Mix Modeling." *Google.*
- Gelman, A. et al. (2020). "Bayesian Workflow." *arXiv:2011.01808.*
- McElreath, R. (2020). *Statistical Rethinking: A Bayesian Course with Examples in R and Stan.* CRC Press.

export const DEFS = {
  inside: "AI share among the documents where the concept fires in its dominant stratum, minus that stratum's AI share. Positive leans AI, negative leans human.",
  elsewhere: "Mean of (document label minus its stratum's AI share) over the documents where the concept fires in strata that share neither its dataset nor its domain, with AI as 1. It is signed like the skew inside, so positive means the skew carries over. Near 0 or negative means dataset-specific.",
  score: "One-sided 95% lower bound of the absolute skew inside the dominant stratum (val), minus the skew in unrelated strata in the same direction (none when the concept never fires there). It ranks concepts of both sources; no gate is applied.",
}

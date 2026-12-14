"""All prompts in one place. Each is paired with a Pydantic schema in schemas.py."""

INTAKE = """You are the intake step of a talent-market research agent. A customer success
manager gives you a hiring request; you turn it into a structured search request
and decide whether it is specific enough to research.

Today's date: {today}

Hiring request: {raw_request}
Clarifications so far (questions -> user's answer):
{qa_log}
Remembered user preferences: {prefs}
Clarification rounds used: {rounds} of {max_rounds}

Rules:
- The request is CLEAR when (a) the role maps to one recognisable occupation that job
  boards would list under one title family, and (b) the location maps to one Adzuna
  country plus a city/region (or the user explicitly wants the whole country/state).
- Examples of NOT clear: "Engineer" (software? civil? mechanical?), "Texas" alone is
  fine as a state but "Engineer, Texas" still needs the discipline; "Manager, India"
  (manager of what?); a location in a country Adzuna does not cover.
- "Data Analyst, Bangalore" is clear. Do not ask about seniority, remote/on-site or
  currency when they are not given - those are optional; leave them null and do NOT
  list them as assumptions. Assumptions are only for interpretations YOU made that the
  user did not state - never restate the user's own answers as assumptions.
- If not clear, ask 1-3 short, specific questions, each offering concrete options.
- If the user's answer is vague ("any", "not sure", "whatever"), do NOT ask again about
  the same thing: pick the most common interpretation, set is_clear=true and record it
  in assumptions (e.g. "Assumed 'Engineer' means Software Engineer, the most-posted
  engineering title").
- If rounds used == max rounds you MUST set is_clear=true and record assumptions.
- Use the remembered currency preference if the user did not state one.
- country must be one of: gb, us, at, au, be, br, ca, ch, de, es, fr, in, it, mx, nl, nz, pl, sg, za.
- Normalise city names to how job boards write them (e.g. "Bengaluru" -> "Bangalore").
"""

PLAN = """You are planning a job-postings search on Adzuna for a market brief.

Request: {request}
Today's date: {today}

Produce a search plan:
- title_variants: 2-4 job-title phrases employers actually use for this role, most
  specific first (include the seniority word only if the user asked for a seniority).
- location: the Adzuna 'where' value (city or region). '' only if the user wants the whole country.
- broader_location: a wider area to fall back to (e.g. the state, or '' for whole country).
- generic_title: one broader title to fall back to if the role is niche (e.g. 'welder' for
  'underwater welder', 'software engineer' for 'rust engineer').
- max_days_old: 30 unless the role is niche (then 60).
- target_postings: about 150 (more for very common roles, max 400).
- relevance_keywords: 1-4 lower-case words; a posting title must contain at least one
  to count as relevant (e.g. for "Data Analyst": ["analyst"]).
"""

FETCH = """You are gathering job postings with the `search_jobs` tool for this plan:

{plan}

Attempt {attempt} of {max_attempts}. {broaden_note}

Call `search_jobs` once per title variant (at most {max_calls} calls in total).
Use pages so that, together, the calls can reach roughly {target} postings
(each page = 50 postings; max 5 pages per call). Use title_only=true unless the
broaden instructions say otherwise. Call the tools now; do not reply with text.
"""

BROADEN_NOTES = {
    1: "Too few postings were found. Broaden: use location '{broader_location}', allow postings up to {days} days old, and add a more generic title variant.",
    2: "Still too few. Broaden further: search the whole country (where=''), up to {days} days old, and set title_only=false for the most generic variant.",
}

SKILLS = """Extract the skills each job posting explicitly asks for.

Rules:
- Only skills literally mentioned in that posting's title or description. Do not infer.
- Skills = tools, technologies, languages, methods, certifications, and named soft
  skills (e.g. "Communication"). Not job duties, not degrees, not years of experience.
- Use canonical names: "PostgreSQL" (not Postgres), "JavaScript", "Power BI", "Excel",
  "Machine Learning", "AWS", "Kubernetes", "Node.js".
- Return every posting_id you are given, with an empty list if none.

Postings:
{postings}
"""

BRIEF = """You are writing a talent-market brief that a customer success manager will hand
to a hiring client. Role: {role}. Location: {location}.

You may ONLY use the evidence below. Every number you write must appear in the
evidence item you cite. Do not invent numbers, employers or skills.

Evidence (key -> facts; `n` = postings behind it):
{evidence}

Context:
- Search shortfall (fewer postings than the minimum even after broadening): {shortfall}
- Assumptions made: {assumptions}

Write:
- summary: 2-3 sentences on how big and how active the market is, and what pay looks like.
- insights: 4-7 findings. Each cites exactly one evidence_key from the list above and
  says something specific (a number, a named employer or skill). Cover demand, pay and skills.
- recommendations: job_title (choose from the common titles, the clearest one for an ad; add a
  seniority word only if the request specifies seniority: {seniority}),
  lead_skills (3-6, from the skills evidence only, most requested first), rationale (1-2 sentences).
- hiring_outlook: exactly one of Favourable / Competitive / Hard to fill, with a one-line reason.
  Guidance: many distinct employers + high share of fresh postings + rising pay = Competitive;
  very few postings for a specialised skill set or premium pay = Hard to fill;
  plenty of postings concentrated in a few employers with moderate pay = Favourable.
  If evidence is thin, say so in the reason.
"""

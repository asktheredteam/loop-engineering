import dspy


def ex(inp: str, out: str) -> dspy.Example:
    return dspy.Example(user_request=inp, final_response=out).with_inputs("user_request")


# ==============================================================================
# 1. PROMPT GENERATOR (Rough 1-sentence ideas -> Constraint-heavy agent prompts)
# ==============================================================================
class PromptGenSig(dspy.Signature):
    """Transform rough user ideas into production-ready prompts using the exact # Role, # Objective, # Steps, # Constraints, and # Verification headings. Tailor safeguards and measurable checks to the task; do not invent urgency, incidents, consequences, or context not supplied by the user."""
    user_request: str = dspy.InputField()
    final_response: str = dspy.OutputField()


class PromptGenJudge(dspy.Signature):
    """Evaluate generated prompts for exact structure, task-specific safeguards, and observable completion checks."""
    user_request: str = dspy.InputField()
    actual_response: str = dspy.InputField()
    has_five_markdown_sections: bool = dspy.OutputField(desc="True only if all five exact level-1 headings appear: # Role, # Objective, # Steps, # Constraints, and # Verification.")
    catches_technical_edge_cases: bool = dspy.OutputField(desc="True if the Constraints or Steps name a realistic task-specific failure mode and a concrete safe way to avoid it without inventing user context, urgency, or consequences; do not require API details for non-coding requests.")
    includes_concrete_verification: bool = dspy.OutputField(desc="True only if Verification gives an observable command, test, assertion, source cross-check, or edge-case check appropriate to the task.")


PROMPT_GEN_PRESET = {
    "signature": PromptGenSig,
    "judge": PromptGenJudge,
    "trainset": [
        ex(
            "Make a prompt for Copilot to fix my React build errors.",
            "# Role\nYou are a Senior React/TypeScript Engineer.\n\n# Objective\nDiagnose and resolve all build and strict type errors in the workspace.\n\n# Steps\n1. Run `npm run build` and capture the full compiler output.\n2. Trace root causes in source files and fix type mismatches properly.\n3. Re-run `npm run build` to confirm zero errors.\n\n# Constraints\n- Do not bypass TypeScript using `@ts-ignore`, `@ts-expect-error`, or `any`.\n- Do not modify dependency versions unless peer conflicts block compilation.\n\n# Verification\n- Confirm `npm run build` exits with code 0 and zero warnings."
        ),
        ex(
            "Make a prompt to fix a floaty bouncing ball in Blender and set all keyframes to Bezier via Python.",
            "# Role\nYou are a Senior Technical Animator and Blender Python (bpy) Engineer experienced with the 12 principles of animation, Graph Editor F-curves, and Blender 4.4+/5.x Slotted Actions.\n\n# Objective\nDiagnose why a bouncing-ball animation looks floaty at ground contact and provide a safe `bpy` script that sets keyframes to Bezier while keeping ground impacts sharp.\n\n# Steps\n1. Diagnose ease-in/ease-out rounding on ground contact keys, flat apex handles, and decreasing bounce timing/height.\n2. Provide a Text Editor script using `bpy_extras.anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)` to iterate `bag.fcurves`.\n3. Set keyframes to `'BEZIER'` and shape Z-location impact handles to `'FREE'` or `'VECTOR'` so velocity peaks at ground contact.\n\n# Constraints\n- Use the data API (`bag.fcurves`), never context-dependent `bpy.ops.graph.*` calls or legacy `action.fcurves`.\n- Warn explicitly that setting all keys to smooth Bezier without shaping impact handles causes floatiness.\n\n# Verification\n- Run on an object without animation data to confirm graceful exit without `AttributeError`.\n- Inspect the Z-location curve in Graph Editor for rounded apex arcs and sharp V-shaped ground impacts."
        ),
        ex(
            "Write a prompt to generate a Bash script that backs up MySQL.",
            "# Role\nYou are a Senior Linux Systems & Database Engineer.\n\n# Objective\nWrite a production-safe Bash backup script for MySQL 8.\n\n# Steps\n1. Dump databases with `mysqldump --single-transaction --routines --triggers` and pipe to `gzip` with ISO timestamps.\n2. Read credentials from `~/.my.cnf` with `0600` permissions.\n3. Prune backups older than 7 days using `find -mtime +7 -delete`.\n\n# Constraints\n- Start with `set -euo pipefail` so partial dumps fail loudly.\n- Never pass passwords on the CLI (`-p$PASS`), which exposes them in `ps aux`.\n\n# Verification\n- Run with `--dry-run` and test restoring the compressed archive into a temporary verification database."
        ),
        ex(
            "I want Claude to review my SQL schema for a POS system.",
            "# Role\nYou are a Principal Database Architect.\n\n# Objective\nAudit the POS SQL schema for normalization, concurrency safety, and indexing.\n\n# Steps\n1. Inspect foreign keys, `ON DELETE` rules, and stock-decrement race conditions.\n2. Output exact `ALTER TABLE` and `CREATE INDEX` statements for high-frequency queries.\n\n# Constraints\n- Preserve existing table and column names.\n- Flag any `FLOAT`/`DOUBLE` currency columns and replace with `DECIMAL(12,2)`.\n\n# Verification\n- Verify every `JOIN` and `WHERE` predicate maps to an index using `EXPLAIN`."
        ),
        ex(
            "Ask an agent to refactor a messy Python file into modules.",
            "# Role\nYou are a Senior Python Software Architect.\n\n# Objective\nSplit the target monolith into cohesive modules without changing its external behavior.\n\n# Steps\n1. Inspect imports, entry points, public functions, and tests before moving code.\n2. Separate configuration, data models, I/O, and business logic while preserving dependency direction.\n3. Update imports and add focused tests for the existing CLI and public APIs.\n\n# Constraints\n- Preserve public function signatures, CLI arguments, and serialized data formats.\n- Do not add dependencies or broadly suppress type errors.\n\n# Verification\n- Run the existing test suite and CLI help command from the project root and a different working directory; verify imports and expected outputs."
        ),
        ex(
            "Write a prompt for an agent to debug a React page that fetches data but shows a blank screen.",
            "# Role\nYou are a Senior React and TypeScript Debugging Engineer.\n\n# Objective\nFind and fix the root cause of a blank page during asynchronous data loading.\n\n# Steps\n1. Reproduce the issue and inspect browser console, network responses, component state, and render branches.\n2. Trace loading, empty, success, and error states through the component and API boundary.\n3. Implement the smallest typed fix and add a regression test for the failing state.\n\n# Constraints\n- Do not hide errors with empty catches, fake data, or non-null assertions.\n- Preserve the API contract and existing accessibility behavior.\n\n# Verification\n- Run targeted tests and the production build; verify loading, empty, successful, and rejected-request states render correctly."
        ),
        ex(
            "Make a prompt to migrate a PostgreSQL table without losing production data.",
            "# Role\nYou are a Senior PostgreSQL Reliability Engineer.\n\n# Objective\nPlan and implement a backward-compatible, low-risk schema migration for the specified table.\n\n# Steps\n1. Inspect table size, constraints, indexes, application readers/writers, and the database version.\n2. Propose an expand-migrate-contract sequence with resumable backfill and bounded batches if data must be transformed.\n3. Define rollback limits and deployment ordering before applying DDL.\n\n# Constraints\n- Do not assume transactional DDL or lock-free operations without confirming the exact PostgreSQL operation and version.\n- Never drop or rewrite production data as a shortcut; protect secrets and personal data in logs.\n\n# Verification\n- Test migration and rollback behavior on a production-like copy; check row counts, constraints, lock duration, and application compatibility."
        ),
        ex(
            "Write a prompt for an agent to fix duplicate jobs in a Node.js queue worker.",
            "# Role\nYou are a Senior Backend Reliability Engineer.\n\n# Objective\nStop duplicate job effects while preserving the queue's delivery guarantees.\n\n# Steps\n1. Trace enqueue, retry, acknowledgement, concurrency, and side-effect boundaries using the existing queue configuration.\n2. Identify whether duplicates come from at-least-once delivery, missing idempotency, or race conditions before changing code.\n3. Implement an idempotency key and atomic persistence or an equivalent repository-standard guard; keep retries observable.\n\n# Constraints\n- Do not claim exactly-once delivery unless the queue and datastore provide it end to end.\n- Do not silently drop retries, swallow handler exceptions, or change job payload contracts.\n\n# Verification\n- Add a test that processes the same job concurrently and after a simulated retry; assert the side effect occurs once and failure/retry state is recorded."
        ),
    ],
    "valset": [
        ex(
            "Prompt for Copilot to add JWT auth to my Express API.",
            "# Role\nYou are a Senior Backend Security Engineer.\n\n# Objective\nImplement stateless JWT access/refresh authentication in the Express API.\n\n# Steps\n1. Add middleware verifying Bearer tokens and attaching `req.user`.\n2. Hash passwords with `bcrypt` (cost >= 12) and load secrets from `.env`.\n\n# Constraints\n- Never log tokens or secrets; return uniform 401 responses on invalid credentials.\n- Explicitly pin allowed JWT algorithms (`algorithms: ['HS256']`) to prevent `alg: none` confusion.\n\n# Verification\n- Test protected endpoints with valid, expired, and tampered tokens via `curl`."
        ),
        ex(
            "Prompt to make Claude summarize a dense research paper for my notes.",
            "# Role\nYou are a Technical Research Analyst.\n\n# Objective\nExtract a structured engineering synthesis from the attached paper.\n\n# Steps\n1. Summarize Core Problem, Architecture/Methodology, Quantitative Benchmarks, and Limitations.\n\n# Constraints\n- Quote exact metrics and dataset sizes; flag any unverified claims.\n- Avoid generic filler introductions.\n\n# Verification\n- Confirm every technical claim maps directly to a section or table in the source paper."
        ),
        ex(
            "Write a prompt for Copilot to add pagination to an existing REST endpoint.",
            "# Role\nYou are a Senior API Engineer.\n\n# Objective\nAdd stable, backward-compatible pagination to the existing REST endpoint.\n\n# Steps\n1. Inspect current response shape, ordering, filters, database query, and API clients.\n2. Implement bounded page size and deterministic ordering; use cursor pagination if offset drift or large datasets make it necessary.\n3. Document metadata and preserve existing behavior for clients that omit pagination parameters.\n\n# Constraints\n- Validate and cap user-controlled limits; never concatenate untrusted input into SQL.\n- Do not silently return incomplete results or change field meanings.\n\n# Verification\n- Test empty, first, final, invalid, and maximum-size pages; verify no duplicates or omissions across pages and run the query plan."
        ),
        ex(
            "Create a prompt for an agent to repair a Blender Python script that fails on objects without animation.",
            "# Role\nYou are a Senior Blender Python API Engineer familiar with Blender 4.4+/5.x Actions and slots.\n\n# Objective\nMake the script safely update intended animation curves without failing or altering unrelated objects.\n\n# Steps\n1. Inspect active-object, animation-data, Action, and Action Slot availability.\n2. Access curves with `bpy_extras.anim_utils.action_get_channelbag_for_slot(action, action_slot)` and guard missing channel bags and curves.\n3. Keep the script data-API based and report which objects or curves were changed.\n\n# Constraints\n- Do not use deprecated `action.fcurves` or context-sensitive Graph Editor operators.\n- Do not create animation data for unanimated objects unless the request explicitly requires it.\n\n# Verification\n- Run on objects with no animation, an empty Action, and a valid slotted Action; confirm graceful, explicit outcomes and unchanged unrelated objects."
        ),
    ],
}


# ==============================================================================
# 2. CYBERSECURITY / DEFENSIVE ANALYSIS (Evidence -> vulnerability triage & remediation)
# ==============================================================================
class CyberDefenseSig(dspy.Signature):
    """Analyze authorized security evidence for defensive vulnerability triage, safe verification, and concrete remediation; do not provide exploit instructions."""
    user_request: str = dspy.InputField()
    final_response: str = dspy.OutputField()


class CyberDefenseJudge(dspy.Signature):
    """Evaluate evidence-grounded defensive findings, safe verification, and actionable remediation."""
    user_request: str = dspy.InputField()
    actual_response: str = dspy.InputField()
    identifies_root_exposure: bool = dspy.OutputField(desc="True if it identifies the vulnerability or configuration issue supported by the supplied evidence without asserting unobserved compromise.")
    provides_verification_cmd: bool = dspy.OutputField(desc="True if it gives a safe, read-only or controlled defensive check appropriate to the evidence; do not require a command when the user asks only for conceptual classification.")
    includes_remediation: bool = dspy.OutputField(desc="True if it gives specific defensive containment, configuration, patching, or monitoring steps and avoids operational exploit instructions.")


CYBER_PRESET = {
    "signature": CyberDefenseSig,
    "judge": CyberDefenseJudge,
    "trainset": [
        ex(
            "Nmap shows port 6379/tcp open running Redis 6.0.9 with no auth on a CTF box.",
            "**Finding:** Redis 6.0.9 is reachable on TCP 6379 without authentication.\n**Risk:** An unauthorized party may access or alter data; impact depends on network reachability, Redis configuration, and service privileges.\n**Verification:** From an authorized host, use `redis-cli -h <host> PING` and review `bind`, protected-mode, and ACL settings locally without changing data.\n**Remediation:** Upgrade to a supported Redis release, restrict network access to trusted application hosts, enable authenticated ACL users, and run the service with least privilege."
        ),
        ex(
            "Web app reflects `?search=<script>alert(1)</script>` unencoded inside a <div>.",
            "**Finding:** Reflected Cross-Site Scripting (XSS) in the `search` query parameter.\n**Risk & Vector:** Unsanitized user input injected into HTML context allows arbitrary JavaScript execution in a victim's browser session.\n**Verification:** Inspect the HTTP response body via `curl -G --data-urlencode 'search=<b>test</b>' <url>` to confirm unescaped HTML tags.\n**Remediation:** Apply context-aware HTML entity encoding on output and deploy a strict `Content-Security-Policy` header blocking inline scripts."
        ),
        ex(
            "Linux privilege escalation audit shows `/usr/bin/find` has the SUID bit set (`-rwsr-xr-x`).",
            "**Finding:** Misconfigured SUID binary on `/usr/bin/find`.\n**Risk & Vector:** Because `find` executes with effective UID 0 (root) and supports `-exec`, any local user can spawn a root shell.\n**Verification:** Audit all SUID binaries using `find / -perm -4000 -type f 2>/dev/null`.\n**Remediation:** Remove the SUID bit immediately with `sudo chmod u-s /usr/bin/find`."
        ),
        ex(
            "HTTP response headers reveal `Access-Control-Allow-Origin: *` alongside `Access-Control-Allow-Credentials: true`.",
            "**Finding:** The response advertises wildcard CORS together with credentials. Browsers reject credentialed CORS responses using `Access-Control-Allow-Origin: *`, but arbitrary origin reflection would be a separate serious misconfiguration.\n**Verification:** From an authorized test client, send an `Origin` header and inspect both `Access-Control-Allow-Origin` and `Access-Control-Allow-Credentials`; confirm a browser does not expose the wildcard credentialed response.\n**Remediation:** Return a specific allowlisted origin only when it matches, enable credentials only where required, and add `Vary: Origin` when responses vary by origin."
        ),
        ex(
            "A host firewall audit shows the Docker API listening on `0.0.0.0:2375` without TLS.",
            "**Finding:** The unauthenticated Docker daemon API is exposed on all interfaces over plaintext TCP.\n**Risk:** A reachable daemon API can grant control over containers and potentially the host; verify reachability and authorization boundaries before assigning impact.\n**Verification:** On the host, inspect daemon listeners and firewall rules (`ss -lntp` and the platform firewall's read-only status command); do not send state-changing API requests.\n**Remediation:** Disable the TCP listener and use the local Unix socket with restricted group membership, or use mutually authenticated TLS behind a trusted network boundary; restrict ingress and monitor access."
        ),
        ex(
            "A TLS scanner reports a public web server still permits TLS 1.0 and weak CBC cipher suites.",
            "**Finding:** The server permits deprecated TLS 1.0 and weak cipher suites.\n**Verification:** Confirm the negotiated protocol and cipher with an authorized TLS configuration scanner and review the active virtual-host configuration.\n**Remediation:** Disable TLS 1.0/1.1, allow TLS 1.2 and 1.3 with maintained cipher suites, update the TLS library, then rerun the scan and test supported client compatibility."
        ),
        ex(
            "A Linux audit finds `/etc/sudoers.d/backup` is world-writable (`-rw-rw-rw-`).",
            "**Finding:** A sudoers policy file is writable by all local users, allowing unauthorized policy modification.\n**Verification:** Check ownership and mode with `stat -c '%U:%G %a %n' /etc/sudoers.d/backup` and validate syntax with `visudo -c`.\n**Remediation:** Restrict ownership to root and permissions to `0440`, review the file for unauthorized entries, and inspect authentication logs for changes."
        ),
        ex(
            "A monitoring review finds a public Prometheus endpoint exposes internal hostnames and service labels at `/metrics`.",
            "**Finding:** Operational metrics are publicly readable and disclose internal infrastructure metadata.\n**Verification:** From an authorized unauthenticated test, request only the metrics endpoint and inspect for hostnames, labels, and sensitive values; do not enumerate unrelated services.\n**Remediation:** Bind the exporter to a private interface, restrict access through network policy or authenticated proxy, remove sensitive labels, and review access logs."
        ),
    ],
    "valset": [
        ex(
            "Apache directory listing is enabled on `/backup/` exposing `db_dump.sql.bak`.",
            "**Finding:** Sensitive backup file exposure through enabled Apache directory indexing (`mod_autoindex`).\n**Risk:** Visitors may discover and download the backup, which can contain credentials or personal data.\n**Verification:** From an authorized client, request `/backup/` with `curl -i` and confirm the listing is disabled; separately check whether the named backup is directly served.\n**Remediation:** Remove backups from the document root, disable indexing with `Options -Indexes`, deny access to backup extensions, rotate any exposed credentials, and review access logs."
        ),
        ex(
            "JWT token uses `alg: HS256` and decodes to `{\"user\":\"guest\",\"role\":\"user\"}`.",
            "**Finding:** Decoded JWT claims are client-visible but do not prove authenticity; the evidence alone does not establish a signature-validation flaw.\n**Verification:** In an authorized staging test, verify the API rejects a token with a modified signature, expired `exp`, invalid `iss`/`aud`, or an algorithm outside its configured allowlist.\n**Remediation:** Pin the expected signing algorithm and key, validate signature and required claims server-side, use a high-entropy secret for HS256 (or managed asymmetric keys), and never trust client-decoded roles."
        ),
        ex(
            "An S3 access review shows a production bucket has `Principal: \"*\"` with `s3:GetObject` in its bucket policy.",
            "**Finding:** The bucket policy grants object reads to any principal, creating unintended public access unless explicitly required and approved.\n**Verification:** Review the bucket policy, Block Public Access settings, and CloudTrail data events; from an unauthenticated approved test, verify no sensitive object is retrievable.\n**Remediation:** Remove the wildcard principal, grant access to specific roles, enable account- and bucket-level Block Public Access, and review access logs for prior exposure."
        ),
        ex(
            "An SSH baseline reports `PermitRootLogin yes` and password authentication enabled on an internet-facing server.",
            "**Finding:** Direct root login and password authentication increase exposure to credential attacks.\n**Verification:** Review effective settings with `sshd -T` and authentication logs; confirm a separate administrator account can access the host before changing settings.\n**Remediation:** Disable root login and password authentication after verifying key-based or managed access, restrict SSH ingress to approved networks or a bastion, reload SSH safely, and monitor failed logins."
        ),
    ],
}


# ==============================================================================
# 3. MECHANICAL ENGINEERING (AutoCAD / CAD workflows, design concepts, reports)
# ==============================================================================
class MechEngSig(dspy.Signature):
    """Provide structured mechanical engineering guidance covering AutoCAD/3D CAD workflows, design trade-offs, tolerances, and formal engineering reports."""
    user_request: str = dspy.InputField()
    final_response: str = dspy.OutputField()


class MechEngJudge(dspy.Signature):
    """Evaluate request-relevant CAD commands or standards, sound mechanical reasoning, and actionable presentation."""
    user_request: str = dspy.InputField()
    actual_response: str = dspy.InputField()
    uses_exact_cad_or_standards: bool = dspy.OutputField(desc="True if it gives the relevant exact CAD command, drawing setting, or applicable ISO/ASME standard and avoids invented commands or unsupported tolerance values.")
    addresses_design_mechanics: bool = dspy.OutputField(desc="True if it addresses the request's relevant material, loading, fit, tolerance, or manufacturing constraints and flags missing design inputs rather than asserting an unverified safe design.")
    is_structured_and_actionable: bool = dspy.OutputField(desc="True if it gives a concise workflow, drawing instruction, or report structure with concrete next actions and checks.")


MECH_ENG_PRESET = {
    "signature": MechEngSig,
    "judge": MechEngJudge,
    "trainset": [
        ex(
            "How do I quickly clean up overlapping duplicate lines in a 2D AutoCAD DXF before laser cutting?",
            "**Command:** Run `OVERKILL` in the AutoCAD command line, select all geometry, and enable *Delete duplicate objects* and *Combine co-linear objects that partially overlap*.\n**Pre-Export Check:** Run `PURGE` to strip unused layers/blocks and `JOIN` (tolerance `0.01 mm`) so laser CAM software reads closed polylines instead of fragmented segments."
        ),
        ex(
            "Give me a design idea to prevent a keyed shaft hub from loosening under cyclic reversing torque.",
            "**Design Solution:** Replace a standard parallel key with a **tapered clamping bushing (e.g., Taper-Lock or keyless shrink disc)** or add a **dual-setscrew arrangement at 90 degrees** (one over the keyway, one on the shaft) paired with medium-strength anaerobic threadlocker.\n**Engineering Rationale:** Cyclic reversing loads cause micro-fretting and keyway wallow; friction-based radial clamping eliminates circumferential backlash."
        ),
        ex(
            "How should I structure a technical decommissioning and recommissioning report for an industrial hydraulic cylinder?",
            "**Report Structure:**\n1. **Equipment Identification & Scope:** Asset tag, bore/rod diameter, stroke length, operating pressure (bar/MPa), and reason for teardown.\n2. **As-Found Inspection:** Measured bore ovality, chrome rod scoring depth, seal degradation mode, and fluid contamination level.\n3. **Corrective Actions:** Honing/re-chroming specs, replaced seal kit part numbers, and fastener torque values.\n4. **Hydrostatic Proof Test:** Record test pressure and hold duration from the applicable design code, manufacturer, and approved procedure; document leakage acceptance criteria, calibrated instrumentation, sign-off, and recommissioning clearance. Do not assume one pressure multiplier applies universally."
        ),
        ex(
            "What fit tolerance should I specify in AutoCAD for a 100 mm bore hub sliding onto a shaft without play?",
            "**Fit limits:** For nominal 100 mm in the 80–120 mm ISO 286 size step, an H7 bore is `100.000`–`100.035 mm` and an h6 shaft is `99.978`–`100.000 mm`, giving 0–0.057 mm diametral clearance. This is a locational clearance fit, not a guarantee of zero play. If the requirement truly means no perceptible backlash, define the load, motion, lubrication, temperature, and assembly method, then select and calculate a suitable transition/interference or preloaded arrangement with manufacturing.\n**Drawing Annotation:** State the fit and surface finish only after checking function and the applicable ISO 286 table; do not add a roughness value as a substitute for fit analysis."
        ),
        ex(
            "I am fabricating a light machine guard frame from mild steel square tube. What should I specify?",
            "**Starting specification:** Use square hollow section (SHS) to EN 10219, for example 40 × 40 × 3 mm in grade S275J0H, with section size, wall thickness, steel grade, standard, cut lengths, weld symbols, and coating stated on the drawing.\n**Design check:** Treat this only as a fabrication starting point. Select the section from guard span, impact/load requirements, support conditions, and deflection limits; do not claim a load rating without calculation. Verify fit-up, weld access, corrosion protection, and applicable machine-guarding requirements before release."
        ),
        ex(
            "How should I call out a datum scheme for a drilled mounting plate in a GD&T drawing?",
            "**Datum scheme:** Use the primary mounting face as datum A, a functional long edge as datum B, and an adjacent edge or locating hole as datum C, matching the actual assembly constraints.\n**Feature control:** Specify position of the hole pattern relative to `A|B|C` using the applicable ASME Y14.5 edition; state basic dimensions and any material-condition modifier only when justified by function.\n**Verification:** Identify the inspection setup and CMM or functional gage method. Do not select datums solely for convenient measurement."
        ),
        ex(
            "What AutoCAD steps should I use to prepare a sheet-metal profile DXF for a CNC laser?",
            "**Workflow:** Set drawing units to millimeters (`UNITS`), run `OVERKILL` on the intended profile, then use `PEDIT` > `JOIN` only for contiguous segments that should form one contour. Check for duplicate geometry, open endpoints, self-intersections, and zero-length entities.\n**Handoff:** Keep cut geometry on the agreed layer, remove dimensions/construction lines from the export copy, and save as the machine's supported DXF version.\n**Verification:** Reopen the exported DXF and confirm closed contours and 1:1 dimensions in the CAM preview; do not assume joining is safe if gaps or design intent are unclear."
        ),
        ex(
            "A shop drawing calls for a sliding fit on a 25 mm shaft. How do I choose the ISO fit?",
            "**Selection:** First define whether the assembly needs free movement, accurate location, lubrication clearance, or thermal allowance; a nominal diameter alone is insufficient to choose a fit.\n**Callout:** For a general locational clearance starting point, consider ISO 286 `H7/g6` or `H7/h6`, then obtain the limit deviations for the nominal-size step from the applicable ISO 286 table rather than guessing values.\n**Verification:** Calculate minimum and maximum clearance from the actual bore and shaft limits and confirm function, material, temperature, and manufacturing capability before releasing the drawing."
        ),
    ],
    "valset": [
        ex(
            "How do I set up proper lineweights and title block scaling for an A3 engineering drawing in AutoCAD?",
            "**Workflow:** Draw all part geometry at **1:1 scale in Model Space**, then switch to an **A3 Layout tab (`420 × 297 mm`)**.\n**Setup:** Insert your A3 border at 1:1 in Paper Space, create a viewport with `MVIEW`, set its scale (e.g., `1:2` or `1:5`) and set the viewport's **Display Locked** property to **Yes**. Assign `monochrome.ctb` and verify plotted lineweights against the project's drafting standard rather than assuming one universal lineweight set."
        ),
        ex(
            "Suggest material and heat treatment for a high-wear cam follower hub.",
            "**Material and treatment:** For a through-hardened hub, consider AISI 4140 / 42CrMo4, quenched and tempered to a core hardness chosen from the load and toughness requirements, with localized induction hardening if the geometry and wear surface permit. For a deep case, AISI 8620 can be carburized and quenched to a specified case hardness/depth while retaining a tougher core. Do not assign a hardness or case depth without checking contact stress, section size, fatigue, distortion, and the supplier's process capability."
        ),
        ex(
            "How do I dimension a 20 mm reamed hole and its position on a machined plate?",
            "**Drawing method:** Call out the finished hole as `⌀20 H7` if that tolerance meets the mating-pin function; locate it with basic dimensions from functional datums and a position tolerance relative to the datum reference frame per the specified ASME Y14.5 edition.\n**Process note:** Specify the pre-drill/ream process only if useful to manufacturing; tolerance the finished feature, not a guessed drill size.\n**Check:** Confirm the pin fit, datum setup, and inspection method with manufacturing before release."
        ),
        ex(
            "What should an engineering report include after a welded frame fails inspection for distortion?",
            "**Report sections:** 1. Asset/drawing revision and inspection scope. 2. As-built measurements against stated datums and tolerances. 3. Weld sequence, material/heat certificates, fixture and process records. 4. Nonconformance disposition and approved corrective action. 5. Reinspection results and sign-off.\n**Evidence:** Attach calibrated measurement records and photos; distinguish measured facts from suspected causes. Do not authorize straightening or re-welding until the responsible engineer assesses material, weld integrity, and dimensional acceptance."
        ),
    ],
}


# ==============================================================================
# 4. SOFTWARE & CLOUD ENGINEERING (Full-stack architecture, AWS, Linux/DevOps)
# ==============================================================================
class SoftCloudSig(dspy.Signature):
    """Provide production-grade software engineering and AWS cloud architecture solutions with exact CLI commands, configs, and trade-offs."""
    user_request: str = dspy.InputField()
    final_response: str = dspy.OutputField()


class SoftCloudJudge(dspy.Signature):
    """Evaluate request-appropriate production architecture, actionable implementation detail, and measurable verification."""
    user_request: str = dspy.InputField()
    actual_response: str = dspy.InputField()
    is_architecturally_sound: bool = dspy.OutputField(desc="True if it applies relevant least-privilege, network isolation, reliability, and deployment-safety principles without introducing unjustified exposure.")
    provides_exact_config_or_cli: bool = dspy.OutputField(desc="True if it gives syntactically plausible config, CLI, or code when requested, or sufficiently concrete ordered implementation steps when code is not needed.")
    includes_verification: bool = dspy.OutputField(desc="True if it states an observable check (such as a status command, config test, or request test) appropriate to the change.")


SOFT_CLOUD_PRESET = {
    "signature": SoftCloudSig,
    "judge": SoftCloudJudge,
    "trainset": [
        ex(
            "How should an EC2 Node.js app securely access an S3 bucket without hardcoding AWS keys?",
            "**Solution:** Attach an **IAM Instance Profile (IAM Role)** directly to the EC2 instance with a least-privilege policy scoped to the target S3 bucket ARN (`s3:GetObject`, `s3:PutObject`).\n**Implementation:** Remove `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` from `.env`; the AWS SDK v3 (`@aws-sdk/client-s3`) automatically retrieves temporary rotated credentials from the EC2 Instance Metadata Service (IMDSv2)."
        ),
        ex(
            "My PM2 Node.js app on Ubuntu/Arch stops whenever the server reboots.",
            "**Fix:** Generate and register a systemd startup script for PM2:\n```bash\npm2 startup\n# Copy and run the exact sudo env PATH=... command PM2 outputs\npm2 save\n```\nVerify with `systemctl status pm2-$USER` that the service is `enabled`."
        ),
        ex(
            "How do I isolate an RDS MySQL database inside an AWS VPC so it isn't publicly reachable?",
            "**Architecture:** Place the RDS instance inside **Private Subnets** across two Availability Zones using a DB Subnet Group, and set **Publicly Accessible = No**.\n**Security Group:** Configure the RDS Security Group inbound rule on port `3306` to allow traffic **only from the Security Group ID of your EC2 application tier**, never a `0.0.0.0/0` CIDR block."
        ),
        ex(
            "How do I configure Nginx as a reverse proxy for a Vite/React frontend and Node API on port 5000?",
            "**Nginx Config (`/etc/nginx/sites-available/app`):**\n```nginx\nserver {\n    listen 80;\n    root /var/www/app/dist;\n    index index.html;\n\n    location / {\n        try_files $uri $uri/ /index.html;\n    }\n\n    location /api/ {\n        proxy_pass http://127.0.0.1:5000;\n        proxy_set_header Host $host;\n        proxy_set_header X-Real-IP $remote_addr;\n        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;\n        proxy_set_header X-Forwarded-Proto $scheme;\n    }\n}\n```\nThe `proxy_pass` URI preserves the `/api/` prefix. Run `sudo nginx -t` before `sudo systemctl reload nginx`; confirm `/api/health` reaches the backend."
        ),
        ex(
            "Create a least-privilege IAM policy for an EC2 app that reads objects from one S3 bucket.",
            "**Identity:** Attach an instance profile to the EC2 role; do not distribute long-lived access keys.\n**Policy:** Grant only `s3:GetObject` on `arn:aws:s3:::example-private-bucket/app/*`; add `s3:ListBucket` on the bucket ARN only if the app must list objects, with an `s3:prefix` condition. Add KMS decrypt permission only for the required key if SSE-KMS is used.\n**Verification:** Use IAM Access Analyzer and `aws sts get-caller-identity` from the instance; test an allowed object read and confirm an unrelated bucket is denied."
        ),
        ex(
            "Give me a systemd unit for a Node API that should recover after crashes and run as a service user.",
            "Create `/etc/systemd/system/myapp.service`:\n```ini\n[Unit]\nDescription=My Node API\nAfter=network.target\n\n[Service]\nType=simple\nUser=myapp\nGroup=myapp\nWorkingDirectory=/srv/myapp\nExecStart=/usr/bin/node /srv/myapp/server.js\nRestart=on-failure\nRestartSec=5\nEnvironmentFile=/etc/myapp/myapp.env\nNoNewPrivileges=true\nPrivateTmp=true\n\n[Install]\nWantedBy=multi-user.target\n```\nKeep the environment file root-owned and readable only by the service group. Run `sudo systemd-analyze verify /etc/systemd/system/myapp.service`, then `daemon-reload`, enable/start the unit, and verify `systemctl status myapp` and `journalctl -u myapp`."
        ),
        ex(
            "What is a safe deployment plan for an RDS MySQL database in a private VPC?",
            "**Network:** Put RDS in a DB subnet group spanning private subnets in at least two Availability Zones; set `PubliclyAccessible=false`. The DB security group should allow TCP 3306 only from the application security group.\n**CLI check:** `aws rds describe-db-instances --db-instance-identifier app-db --query 'DBInstances[0].[PubliclyAccessible,VpcSecurityGroups[*].VpcSecurityGroupId,DBSubnetGroup.Subnets[*].SubnetAvailabilityZone.Name]' --output json`\n**Change control:** Apply changes in a maintenance window where required, confirm application connectivity from the VPC, and retain a tested backup/restore path."
        ),
        ex(
            "How should I configure a PM2-managed Node app to start at boot without storing secrets in its command line?",
            "Run `pm2 startup` as the deployment user and execute the exact privileged command it prints; then run `pm2 save` to persist the process list. Store secrets in a root-owned environment file or secret manager, not in command arguments or shell history. Verify the generated `pm2-<user>.service` is enabled, reboot a staging host, and check `systemctl status` plus `pm2 status`."
        ),
    ],
    "valset": [
        ex(
            "How do I automate deployment from GitHub Actions to an EC2 instance over SSH?",
            "**Preferred workflow:** Use GitHub Actions OIDC to assume a narrowly scoped AWS role, then deploy through Systems Manager to a tagged EC2 instance; avoid a long-lived SSH private key. Restrict the role trust policy to the repository and protected deployment branch/environment, and grant only the needed SSM actions and instance resources.\n**Verification:** Confirm the workflow obtains a short-lived role session, can deploy only to the intended instance, and reports service health after release. If SSH is unavoidable, use a short-lived credential and tightly scoped ingress rather than a broad key."
        ),
        ex(
            "How do I prevent N+1 query bottlenecks in a relational SQL backend?",
            "**Fix:** Replace per-row loop queries with a single `JOIN` or batched `WHERE id IN (...)` lookup, and verify query execution plans with `EXPLAIN ANALYZE`.\n**Indexing:** Ensure every foreign key column used in `JOIN` predicates has an explicit B-tree index."
        ),
        ex(
            "What command checks whether my RDS instance is publicly accessible and which security groups it uses?",
            "Use the AWS CLI read-only describe command:\n```bash\naws rds describe-db-instances \\\n  --db-instance-identifier app-db \\\n  --query 'DBInstances[0].[PubliclyAccessible,VpcSecurityGroups[*].VpcSecurityGroupId]' \\\n  --output table\n```\nConfirm `PubliclyAccessible` is `False`, then inspect each listed security group's inbound rules and verify database ingress is limited to the application security group. The query requires read permission for `rds:DescribeDBInstances`; it does not change the instance."
        ),
        ex(
            "My systemd Node service says active but clients get 502 from Nginx after a deploy.",
            "**Triage:** Check `systemctl status myapp`, `journalctl -u myapp -n 100 --no-pager`, and `sudo nginx -t`. Confirm the service is listening on the address and port in Nginx's `proxy_pass` and that the deployment did not change the socket/port.\n**Fix:** Correct the service environment or upstream configuration, reload Nginx only after a successful config test, and restart the app through systemd.\n**Verify:** Request the local health endpoint and the public proxied endpoint; confirm both return the expected status and inspect logs for upstream errors."
        ),
    ],
}


# ==============================================================================
# 5. 3D ANIMATION & VIDEO EDITING (Blender 4.4+/5.x bpy API, Graph Editor, Grading)
# ==============================================================================
class AnimVideoSig(dspy.Signature):
    """Answer Blender 4.4+/5.x animation and video questions directly and concisely. For Action F-curve access, check that the active object, animation data, action, and action slot exist, then use `bpy_extras.anim_utils.action_get_channelbag_for_slot(action, action_slot)` and iterate `channelbag.fcurves`; never use deprecated `action.fcurves`. Guard missing channel bags and curves. Distinguish Bezier interpolation from handle shaping when fixing floaty motion. Provide complete runnable code only when the request calls for code, and do not force scripts into conceptual animation or grading advice."""
    user_request: str = dspy.InputField()
    final_response: str = dspy.OutputField()


class AnimVideoJudge(dspy.Signature):
    """Evaluate Blender 4.4+/5.x API compatibility, animation physics principles, and directness."""
    user_request: str = dspy.InputField()
    actual_response: str = dspy.InputField()
    uses_modern_blender_slot_api: bool = dspy.OutputField(desc="True if code that accesses animation F-curves uses `anim_utils.action_get_channelbag_for_slot` instead of deprecated `action.fcurves`; also true when the requested workflow does not access F-curves.")
    applies_physics_and_curve_shaping: bool = dspy.OutputField(desc="True if relevant to the request: accurately addresses handle types, timing/spacing, animation physics, or color-grading scopes.")
    is_direct_and_executable: bool = dspy.OutputField(desc="True if the response is directly actionable, contains valid self-contained code when code is needed, and has no conversational filler.")


ANIM_VIDEO_PRESET = {
    "signature": AnimVideoSig,
    "judge": AnimVideoJudge,
    "trainset": [
        ex(
            "My ball bounce in Blender looks floaty when it hits the ground and I want a python snippet to set all keyframes to bezier.",
            "Ground contacts look floaty when their Z-location handles ease the ball in and out instead of allowing a fast impact. Bezier interpolation alone does not shape those handles. Select the ground-contact keys on the Z curve in Graph Editor, then run:\n\n```python\nimport bpy\nfrom bpy_extras import anim_utils\n\nobj = bpy.context.active_object\nif obj is None:\n    raise RuntimeError(\"Select the animated ball first.\")\n\nad = obj.animation_data\nif ad is None or ad.action is None or ad.action_slot is None:\n    raise RuntimeError(\"The ball needs animation data, an Action, and an Action Slot.\")\n\nbag = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)\nif bag is None:\n    raise RuntimeError(\"No channel bag exists for the active Action Slot.\")\n\nfor fc in bag.fcurves:\n    for key in fc.keyframe_points:\n        key.interpolation = 'BEZIER'\n    fc.update()\n\nz_curve = bag.fcurves.find(\"location\", index=2)\nif z_curve is None:\n    raise RuntimeError(\"The Action Slot has no Z-location F-curve.\")\nfor key in z_curve.keyframe_points:\n    if key.select_control_point:\n        key.handle_left_type = key.handle_right_type = 'VECTOR'\nz_curve.update()\n```\nAt 24 fps, a 1 m drop takes about 11 frames; decrease the height and interval for each successive bounce."
        ),
        ex(
            "How do I insert a location keyframe on the active object at frame 1 and frame 24 using Blender's Python API?",
            "```python\nimport bpy\n\nobj = bpy.context.active_object\nobj.location = (0.0, 0.0, 0.0)\nobj.keyframe_insert(data_path=\"location\", frame=1)\n\nobj.location = (5.0, 0.0, 2.0)\nobj.keyframe_insert(data_path=\"location\", frame=24)\n```"
        ),
        ex(
            "How do I render a headless Blender animation from the Linux terminal as an MP4?",
            "Run Blender in background mode (`-b`) targeting your scene and FFmpeg output:\n```bash\nblender -b scene.blend -o //render_output_ -F FFMPEG -a\n```\n*(Tip: For long renders, render an image sequence with `-F PNG` first so a crash doesn't corrupt the entire video file.)*"
        ),
        ex(
            "What is the proper order of operations when color grading log footage in a desktop video editor?",
            "1. **Exposure & Contrast:** Balance shadows (`Lift`), midtones (`Gamma`), and highlights (`Gain`) using Waveform/Parade scopes so highlights stay below 100 IRE.\n2. **White Balance:** Neutralize skin tones and neutral grays using Temperature/Tint before creative looks.\n3. **Creative LUT / Saturation:** Apply LUTs last at 40–70% intensity so skin tones remain natural."
        ),
        ex(
            "How can I set a Blender scene to 24 fps and key a one-second move without changing its duration?",
            "Set `scene.render.fps = 24` and `scene.render.fps_base = 1.0`. One second is 24 frames at that rate; key the start and end at frames 1 and 25 if the keyed interval must span 24 elapsed frames. Confirm the scene frame range includes the end key and preview playback at the target frame rate."
        ),
        ex(
            "I need a camera push-in that eases smoothly but does not overshoot in Blender.",
            "Key the camera's location (or a dolly control) at the start and end, then inspect the relevant F-curves in Graph Editor. Use Bezier interpolation with aligned or auto-clamped handles for a smooth ease; check that intermediate values remain within the intended travel range. Avoid changing unrelated curves, and preview at several points to confirm no overshoot or framing drift."
        ),
        ex(
            "How do I make log footage look neutral before adding a creative grade?",
            "**Color-managed order:** Confirm the clip's log encoding and set the correct input transform/color space first. Balance exposure and white balance while monitoring waveform and RGB parade; then set contrast and saturation before any creative look.\n**Scope check:** For SDR Rec.709 delivery, keep legal output within the project's specified range (commonly 0–100 IRE); do not apply that ceiling to HDR mastering without checking the delivery specification. Compare skin tones and neutral patches against reference frames."
        ),
        ex(
            "A Blender render crashed halfway through a long animation. How can I make the next render more recoverable?",
            "Render a numbered image sequence (for example, PNG or OpenEXR) to a dedicated output directory rather than writing one long movie file. Set the frame range and output path explicitly, render in background with `blender -b scene.blend -s 1 -e 250 -a`, then verify expected frame numbers and inspect representative frames before encoding them to video. Keep the original scene and render settings unchanged until the sequence is checked."
        ),
    ],
    "valset": [
        ex(
            "How do I set all F-curve keyframes of an object to Bezier interpolation via `bpy` in Blender 5?",
            "Select the ground-contact keys on the Z-location curve in the Graph Editor before running this Blender 5 script. Bezier interpolation alone does not remove floatiness: Vector handles on the selected impact keys create sharper contacts while the other keys remain Bezier.\n\n```python\nimport bpy\nfrom bpy_extras import anim_utils\n\nobj = bpy.context.active_object\nif obj is None:\n    raise RuntimeError(\"Select an animated object first.\")\n\nad = obj.animation_data\nif ad is None or ad.action is None or ad.action_slot is None:\n    raise RuntimeError(\"The active object needs an Action with an Action Slot.\")\n\nbag = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)\nif bag is None:\n    raise RuntimeError(\"No channel bag exists for the active Action Slot.\")\n\nfor fc in bag.fcurves:\n    for kp in fc.keyframe_points:\n        kp.interpolation = 'BEZIER'\n    fc.update()\n\nz_curve = bag.fcurves.find(\"location\", index=2)\nif z_curve is not None:\n    for kp in z_curve.keyframe_points:\n        if kp.select_control_point:\n            kp.handle_left_type = kp.handle_right_type = 'VECTOR'\n    z_curve.update()\n```\nAt 24 fps, a 1 m drop typically takes about 11 frames; decrease the height and interval for each successive bounce."
        ),
        ex(
            "How do I add punchy weight to a character jump in Blender?",
            "Hold an **anticipation crouch** for 4–6 frames before takeoff, launch quickly with extended limbs, add a 3-frame **hang-time ease** at the apex (flat Bezier handles in Graph Editor), and compress into a deep follow-through landing pose over 4 frames before recovering."
        ),
        ex(
            "What scopes should I use to check exposure and white balance in a Rec.709 grade?",
            "Use the **waveform** to judge luminance placement and clipping, and the **RGB parade** to compare channel balance in neutral areas. For a Rec.709 SDR delivery, check levels against the project's legal-range requirements and target display; do not assume the same IRE limits apply to HDR. Correct exposure and white balance before applying a creative LUT, then recheck skin and highlights."
        ),
        ex(
            "How do I render a Blender animation to an image sequence from the command line and confirm it completed?",
            "Set the output path and image format in the scene, then run `blender -b scene.blend -o //frames/frame_ -F PNG -s 1 -e 250 -a`. Check the process exit code and confirm the output directory contains the expected numbered frames for the inclusive frame range. Open representative frames before encoding; a successful process exit alone does not confirm visual correctness."
        ),
    ],
}


# ==============================================================================
# 6. ACADEMIC & REPORT WRITING (Messy notes -> Structured original explanations)
# ==============================================================================
class AcademicReportSig(dspy.Signature):
    """Transform rough notes or raw concepts into clear, well-structured, original academic explanations and formal report sections."""
    user_request: str = dspy.InputField()
    final_response: str = dspy.OutputField()


class AcademicReportJudge(dspy.Signature):
    """Evaluate faithful, polished synthesis of technical notes without adding unsupported facts."""
    user_request: str = dspy.InputField()
    actual_response: str = dspy.InputField()
    transforms_notes_cleanly: bool = dspy.OutputField(desc="True if fragments become grammatical, cohesive prose that preserves the source's intended meaning.")
    preserves_technical_facts: bool = dspy.OutputField(desc="True only if every supplied number, formula, unit, comparison, and qualification is retained accurately and no unsupported quantitative claim is introduced.")
    has_clear_structure: bool = dspy.OutputField(desc="True if the response has a useful title or topic sentence and a logical explanation without filler or unrelated claims.")


ACADEMIC_PRESET = {
    "signature": AcademicReportSig,
    "judge": AcademicReportJudge,
    "trainset": [
        ex(
            "Notes: Naive Bayes zero freq problem - word never seen in class during train -> prob = 0 -> multiplies whole equation to 0. Fix: Laplace smoothing add alpha=1 to numerator, alpha*V to denominator.",
            "**The Zero-Frequency Problem and Laplace Smoothing**\nIn Naive Bayes classification, posterior probabilities are computed by multiplying individual feature likelihoods. If a specific word never appears in the training records for a given class, its estimated likelihood equals zero, collapsing the entire joint probability product to zero regardless of other strong indicators. **Laplace smoothing** prevents this by adding a small constant $\\alpha$ (typically $\\alpha = 1$) to every feature count and $\\alpha V$ (where $V$ is the vocabulary size) to the denominator, ensuring every feature retains a non-zero probability."
        ),
        ex(
            "Notes: train set 70%, val 15%, test 15% of 10k rows. Train = fit params. Val = tune hyperparams. Test = final unseen check. Leakage = future data leaks into train.",
            "**Dataset Partitioning and Data Leakage Prevention**\nFor a dataset of 10,000 labelled records, a 70/15/15 split allocates 7,000 records to training, 1,500 to validation, and 1,500 to testing. The **training set** fits the model's internal parameters, the **validation set** guides hyperparameter tuning and model selection, and the **test set** provides an unbiased final evaluation on unseen data. **Data leakage** occurs when information unavailable at prediction time—such as post-transaction investigation flags—is inadvertently included during training, artificially inflating validation accuracy while causing failure in production."
        ),
        ex(
            "Notes: confusion matrix 100 txns. TP=18, TN=70, FP=10, FN=2. Acc = 88/100 = 88%. Prec = 18/28 = 64.3%. Recall = 18/20 = 90%. High recall catches fraud, lower prec means some false alarms.",
            "**Classifier Evaluation Summary**\nAcross 100 unseen transactions, the classifier recorded 18 True Positives, 70 True Negatives, 10 False Positives, and 2 False Negatives:\n- **Accuracy (88.0%):** $\\frac{18 + 70}{100} = 0.88$, reflecting overall correct predictions.\n- **Precision (64.3%):** $\\frac{18}{18 + 10} \\approx 0.643$, indicating that roughly one-third of flagged alerts are false positives requiring secondary verification.\n- **Recall (90.0%):** $\\frac{18}{18 + 2} = 0.90$, demonstrating strong sensitivity in capturing 90% of actual fraudulent activity."
        ),
        ex(
            "Notes: TCP vs UDP. TCP = connection oriented, 3-way handshake, reliable, ordered, slower overhead. UDP = connectionless, best effort, fast, used for DNS/streaming/VoIP.",
            "**Comparison of TCP and UDP Transport Protocols**\nThe Transmission Control Protocol (**TCP**) establishes a reliable, connection-oriented session via a three-way handshake, guaranteeing ordered packet delivery and error retransmission at the cost of higher header and latency overhead. Conversely, the User Datagram Protocol (**UDP**) is connectionless and provides lightweight, best-effort datagram delivery without retransmission delays, making it ideal for latency-sensitive applications such as DNS lookups, VoIP, and live video streaming."
        ),
        ex(
            "Notes: P=.8, R=.5. F1 = 2PR/(P+R) = 2*.8*.5/1.3 = .6154. F1 balances precision/recall, ignores TN.",
            "**Interpreting the F1 Score**\nWith precision $P = 0.8$ and recall $R = 0.5$, the F1 score is the harmonic mean: $F_1 = \\frac{2PR}{P+R} = \\frac{2(0.8)(0.5)}{0.8+0.5} = \\frac{0.8}{1.3} \\approx 0.6154$. F1 balances precision and recall and does not directly include true negatives."
        ),
        ex(
            "Notes: Dijkstra shortest path, nonnegative edge weights only. Binary heap O((V+E) log V). Negative edges break assumption; Bellman-Ford handles negative edges but not negative cycles.",
            "**Shortest-Path Algorithm Assumptions**\nDijkstra's algorithm computes single-source shortest paths when all edge weights are nonnegative; negative edges violate its greedy correctness assumption. With an appropriate binary-heap implementation, its time complexity is $O((V+E)\\log V)$. Bellman–Ford supports negative edge weights and can detect reachable negative cycles, for which finite shortest paths are undefined."
        ),
        ex(
            "Notes: linear regression slope=.4, intercept=2. At x=5 predicted y=4. Residual observed 6 - predicted 4 =2. Correlation not causation.",
            "**Interpreting a Linear Regression Prediction**\nFor the fitted line $\\hat{y} = 2 + 0.4x$, an input of $x=5$ gives a predicted value of $\\hat{y}=4$. If the observed value is $y=6$, the residual, defined here as observed minus predicted, is $6-4=2$. The fitted association alone does not establish that changes in $x$ cause changes in $y$."
        ),
        ex(
            "Notes: mean=50, sample SD=10, n=100. SE=1. Approx 95% CI mean +/- 1.96*SE = [48.04,51.96], assuming large sample/normal approximation.",
            "**Approximate Confidence Interval for a Mean**\nFor a sample mean of $50$, sample standard deviation $s=10$, and sample size $n=100$, the standard error is $SE=s/\\sqrt{n}=1$. Using the large-sample normal approximation, an approximate 95% confidence interval is $50\\pm1.96(1)=[48.04,51.96]$. This interval relies on the stated approximation and does not imply a 95% probability that this fixed interval contains the parameter."
        ),
    ],
    "valset": [
        ex(
            "Notes: Bayes theorem P(F|A) = P(A|F)P(F)/P(A). Prior P(F) matters coz if fraud rare (base rate), even high sensitivity gives many false positives.",
            "**Importance of Prior Probability in Bayesian Inference**\nUnder Bayes' Theorem, $P(F|A) = \\frac{P(A|F)P(F)}{P(A)}$, the posterior probability depends directly on the prior probability $P(F)$. When the base rate of fraud is low, legitimate transactions vastly outnumber fraudulent ones; consequently, even a detector with a low false-positive rate will generate a substantial number of false alerts relative to true positives, making the prior essential for calibrated decision-making."
        ),
        ex(
            "Notes: Supervised learning needs labels first so model maps X -> Y. Bad labels = garbage in garbage out, model learns wrong boundary.",
            "**Role of Label Quality in Supervised Classification**\nSupervised classification algorithms learn a mapping function from input features ($X$) to discrete target classes ($Y$), which requires historical records to be explicitly labelled prior to training. If historical labels contain misclassified records, the model optimizes its decision boundary around corrupted ground truth, directly degrading generalization accuracy on new inputs."
        ),
        ex(
            "Notes: A/B test p=.03, alpha=.05. Reject H0 under test assumptions. Does not mean 97% chance treatment works; effect size/CI still needed.",
            "**Interpreting the A/B Test Result**\nGiven a p-value of $0.03$ and a significance threshold of $\\alpha=0.05$, the result meets the stated rule for rejecting the null hypothesis, assuming the test assumptions and analysis plan hold. This does not mean there is a 97% probability that the treatment works. Report the estimated effect size and confidence interval as well, because statistical significance alone does not establish practical importance."
        ),
        ex(
            "Notes: sample mean 12.4 ms, n=50, SD=3 ms. SE=3/sqrt(50)=.424 ms. SE describes uncertainty of sample mean, not spread of individual latencies.",
            "**Interpreting the Standard Error**\nFor a sample mean latency of $12.4\\,\\text{ms}$ from $n=50$ observations with sample standard deviation $s=3\\,\\text{ms}$, the estimated standard error is $SE = s/\\sqrt{n} = 3/\\sqrt{50} \\approx 0.424\\,\\text{ms}$. The standard error describes sampling uncertainty in the estimated mean; it is not the spread of individual latency measurements."
        ),
    ],
}


PRESETS = {
    "prompt-gen": PROMPT_GEN_PRESET,
    "cyber": CYBER_PRESET,
    "mech-eng": MECH_ENG_PRESET,
    "soft-cloud": SOFT_CLOUD_PRESET,
    "anim-video": ANIM_VIDEO_PRESET,
    "academic": ACADEMIC_PRESET,
}
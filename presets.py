import dspy


def ex(inp: str, out: str) -> dspy.Example:
    return dspy.Example(user_request=inp, final_response=out).with_inputs("user_request")


# ==============================================================================
# 1. PROMPT GENERATOR (Rough 1-sentence ideas -> Constraint-heavy agent prompts)
# ==============================================================================
class PromptGenSig(dspy.Signature):
    """Transform rough user ideas into rigorous, production-ready Markdown system prompts for coding agents and LLMs."""
    user_request: str = dspy.InputField()
    final_response: str = dspy.OutputField()


class PromptGenJudge(dspy.Signature):
    """Evaluate if the generated prompt follows the 5-part Markdown spec with domain traps and verification checks."""
    user_request: str = dspy.InputField()
    actual_response: str = dspy.InputField()
    has_five_markdown_sections: bool = dspy.OutputField(desc="True if it uses # Role, # Objective, # Steps, # Constraints, and # Verification.")
    catches_technical_edge_cases: bool = dspy.OutputField(desc="True if it explicitly warns against common API pitfalls, silent failures, or naive shortcuts.")
    includes_concrete_verification: bool = dspy.OutputField(desc="True if # Verification defines observable tests, console checks, or edge-case dry runs.")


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
    ],
}


# ==============================================================================
# 2. CYBERSECURITY / CTF DEFENSIVE ANALYSIS (Recon outputs -> Vulnerability & fix)
# ==============================================================================
class CyberDefenseSig(dspy.Signature):
    """Analyze reconnaissance logs, packet captures, or CTF artifacts to identify vulnerabilities, attack vectors, and defensive remediations."""
    user_request: str = dspy.InputField()
    final_response: str = dspy.OutputField()


class CyberDefenseJudge(dspy.Signature):
    """Evaluate technical accuracy, structured breakdown, and defensive remediation quality."""
    user_request: str = dspy.InputField()
    actual_response: str = dspy.InputField()
    identifies_root_exposure: bool = dspy.OutputField(desc="True if it pinpoints the exact service, misconfiguration, or vulnerability class.")
    provides_verification_cmd: bool = dspy.OutputField(desc="True if it provides safe diagnostic or verification commands.")
    includes_remediation: bool = dspy.OutputField(desc="True if it specifies concrete hardening or patching steps.")


CYBER_PRESET = {
    "signature": CyberDefenseSig,
    "judge": CyberDefenseJudge,
    "trainset": [
        ex(
            "Nmap shows port 6379/tcp open running Redis 6.0.9 with no auth on a CTF box.",
            "**Finding:** Unauthenticated Redis instance exposed on TCP 6379.\n**Risk & Vector:** Attackers can enumerate keys, dump sensitive session data, or write SSH keys/cron jobs if Redis runs as a privileged user.\n**Verification:** Check binding and auth status with `redis-cli -h <target> ping` and inspect `CONFIG GET dir`.\n**Remediation:** Bind Redis to `127.0.0.1` in `/etc/redis/redis.conf`, enforce `requirepass` with a strong secret, and run under a non-root service account."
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
            "**Finding:** Overly permissive Cross-Origin Resource Sharing (CORS) policy.\n**Risk & Vector:** If the server dynamically reflects arbitrary `Origin` headers with credentials enabled, malicious sites can read authenticated API responses.\n**Verification:** Send `curl -I -H 'Origin: https://evil.example' <api_url>` and inspect `Access-Control-Allow-Origin`.\n**Remediation:** Replace wildcard/origin reflection with an explicit allowlist of trusted origins."
        ),
    ],
    "valset": [
        ex(
            "Apache directory listing is enabled on `/backup/` exposing `db_dump.sql.bak`.",
            "**Finding:** Sensitive file exposure via enabled directory indexing (`mod_autoindex`).\n**Risk & Vector:** Unauthenticated users can download database backups containing password hashes and PII.\n**Verification:** Check directory response with `curl -I <url>/backup/`.\n**Remediation:** Remove backup files from the web root, disable indexing via `Options -Indexes`, and block `.bak`/`.sql` extensions in server config."
        ),
        ex(
            "JWT token uses `alg: HS256` and decodes to `{\"user\":\"guest\",\"role\":\"user\"}`.",
            "**Finding:** Client-inspectable JWT claims requiring signature and algorithm validation checks.\n**Risk & Vector:** Weak HMAC secrets allow offline brute-forcing, and unvalidated `alg` headers risk algorithm-confusion attacks.\n**Verification:** Test offline cracking against a wordlist using `hashcat -m 16500 jwt.txt wordlist.txt` in a lab environment.\n**Remediation:** Enforce explicit algorithm allowlisting (`HS256` or `RS256`) on the backend and rotate to a 256-bit cryptographically random signing secret."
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
    """Evaluate precision of CAD commands/standards, mechanical design rigor, and engineering report structure."""
    user_request: str = dspy.InputField()
    actual_response: str = dspy.InputField()
    uses_exact_cad_or_standards: bool = dspy.OutputField(desc="True if it cites exact AutoCAD commands, GD&T symbols, or ISO/ASME standards.")
    addresses_design_mechanics: bool = dspy.OutputField(desc="True if it accounts for material, load paths, fits, or manufacturability.")
    is_structured_and_actionable: bool = dspy.OutputField(desc="True if organized clearly for shop-floor drawing or formal reporting.")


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
            "**Report Structure:**\n1. **Equipment Identification & Scope:** Asset tag, bore/rod diameter, stroke length, operating pressure (bar/MPa), and reason for teardown.\n2. **As-Found Inspection:** Measured bore ovality, chrome rod scoring depth, seal degradation mode, and fluid contamination level.\n3. **Corrective Actions:** Honing/re-chroming specs, replaced seal kit part numbers, and fastener torque values.\n4. **Hydrostatic Proof Test:** Test pressure ($1.5\\times$ working pressure), hold duration, zero-leakage sign-off, and recommissioning clearance."
        ),
        ex(
            "What fit tolerance should I specify in AutoCAD for a 100 mm bore hub sliding onto a shaft without play?",
            "**Recommended Fit:** Specify an **ISO H7/h6 locational clearance fit** (`Ø100 H7` bore: `100.000` to `100.035 mm`; `Ø100 h6` shaft: `99.978` to `100.000 mm`).\n**Drawing Annotation:** Label the bore dimension `Ø100 H7 (+0.035 / 0.000)` with a surface roughness callout of `Ra 1.6 µm` to prevent galling during assembly."
        ),
    ],
    "valset": [
        ex(
            "How do I set up proper lineweights and title block scaling for an A3 engineering drawing in AutoCAD?",
            "**Workflow:** Draw all part geometry at **1:1 scale in Model Space**, then switch to an **A3 Layout tab (`420 × 297 mm`)**.\n**Setup:** Insert your A3 border at 1:1 in Paper Space, create a viewport with `MVIEW`, set the viewport scale (e.g., `1:2` or `1:5`) and lock it (`DISPLAYLOCK`), and assign `monochrome.ctb` plot style with object lineweights (`0.50 mm` visible edges, `0.25 mm` hidden/centerlines)."
        ),
        ex(
            "Suggest material and heat treatment for a high-wear cam follower hub.",
            "**Material:** Use **AISI 4140 (42CrMo4) alloy steel** or **AISI 8620 case-hardening steel**.\n**Treatment:** Carburize and quench/temper to **58–62 HRC** surface hardness (`0.8–1.2 mm` case depth) while retaining a tough, ductile core (`30–35 HRC`) to absorb shock loads without brittle fracture."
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
    """Evaluate architectural soundness, security best practices, and exact command/code accuracy."""
    user_request: str = dspy.InputField()
    actual_response: str = dspy.InputField()
    is_architecturally_sound: bool = dspy.OutputField(desc="True if it follows least-privilege, scalability, or clean architecture principles.")
    provides_exact_config_or_cli: bool = dspy.OutputField(desc="True if it includes exact AWS CLI, SQL, Nginx, or code snippets.")
    avoids_fluff: bool = dspy.OutputField(desc="True if it gets straight to the solution without generic filler.")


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
            "**Nginx Config (`/etc/nginx/sites-available/app`):**\n```nginx\nserver {\n    listen 80;\n    root /var/www/app/dist;\n    index index.html;\n\n    location / {\n        try_files $uri /index.html;\n    }\n\n    location /api/ {\n        proxy_pass [http://127.0.0.1:5000/](http://127.0.0.1:5000/);\n        proxy_set_header Host $host;\n        proxy_set_header X-Real-IP $remote_addr;\n    }\n}\n```\nValidate with `sudo nginx -t && sudo systemctl reload nginx`."
        ),
    ],
    "valset": [
        ex(
            "How do I automate deployment from GitHub Actions to an EC2 instance over SSH?",
            "**Workflow:** Store the private SSH key, host IP, and username in **GitHub Repository Secrets**, then add a deployment step in `.github/workflows/deploy.yml` that runs `git pull origin main && npm ci && npm run build && pm2 reload all` over SSH.\n**Security:** Restrict the EC2 Security Group or use AWS Systems Manager (SSM) `send-command` to avoid leaving port 22 open to the public internet."
        ),
        ex(
            "How do I prevent N+1 query bottlenecks in a relational SQL backend?",
            "**Fix:** Replace per-row loop queries with a single `JOIN` or batched `WHERE id IN (...)` lookup, and verify query execution plans with `EXPLAIN ANALYZE`.\n**Indexing:** Ensure every foreign key column used in `JOIN` predicates has an explicit B-tree index."
        ),
    ],
}


# ==============================================================================
# 5. 3D ANIMATION & VIDEO EDITING (Blender 4.4+/5.x bpy API, Graph Editor, Grading)
# ==============================================================================
class AnimVideoSig(dspy.Signature):
    """Provide actionable 3D animation, Blender 4.4+/5.x Python API (`bpy`) using Slotted Actions, Graph Editor curve shaping, and video post-production workflows."""
    user_request: str = dspy.InputField()
    final_response: str = dspy.OutputField()


class AnimVideoJudge(dspy.Signature):
    """Evaluate Blender 4.4+/5.x API compatibility, animation physics principles, and directness."""
    user_request: str = dspy.InputField()
    actual_response: str = dspy.InputField()
    uses_modern_blender_slot_api: bool = dspy.OutputField(desc="True if Python code uses `anim_utils.action_get_channelbag_for_slot` (or checks slot API) rather than deprecated `action.fcurves`.")
    applies_physics_and_curve_shaping: bool = dspy.OutputField(desc="True if it addresses handle types (FREE/VECTOR/BEZIER), timing/spacing, or color-grading scopes accurately.")
    is_direct_and_executable: bool = dspy.OutputField(desc="True if code is valid, self-contained, and free of conversational filler.")


ANIM_VIDEO_PRESET = {
    "signature": AnimVideoSig,
    "judge": AnimVideoJudge,
    "trainset": [
        ex(
            "My ball bounce in Blender looks floaty when it hits the ground and I want a python snippet to set all keyframes to bezier.",
            "Floatiness comes from ground contact keys easing in and out instead of hitting at peak velocity. Setting keys to Bezier alone keeps handles rounded unless you also shape the Z-location handles:\n\n```python\nimport bpy\nfrom bpy_extras import anim_utils\n\nad = bpy.context.object.animation_data\nbag = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)\n\nfor fc in bag.fcurves:\n    for k in fc.keyframe_points:\n        k.interpolation = 'BEZIER'\n    fc.update()\n\nfc = bag.fcurves.find(\"location\", index=2)\nkeys = fc.keyframe_points\nfor k in keys:\n    k.handle_left_type = k.handle_right_type = 'FREE'\n\nfor a, b in zip(keys, keys[1:]):\n    x0, y0 = a.co\n    x1, y1 = b.co\n    dx, dy = (x1 - x0) / 3, y1 - y0\n    if dy < 0:   # falling: hang at apex, hit fast\n        a.handle_right = (x0 + dx, y0)\n        b.handle_left = (x1 - dx, y1 - 2 * dy / 3)\n    else:        # rising: rebound fast, slow at apex\n        a.handle_right = (x0 + dx, y0 + 2 * dy / 3)\n        b.handle_left = (x1 - dx, y1)\nfc.update()\n```\nAt 24 fps, keep a 1 m drop around 11 frames and shorten both height and frame duration on each successive bounce."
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
    ],
    "valset": [
        ex(
            "How do I set all F-curve keyframes of an object to Bezier interpolation via `bpy` in Blender 5?",
            "```python\nimport bpy\nfrom bpy_extras import anim_utils\n\nad = bpy.context.active_object.animation_data\nbag = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)\nfor fc in bag.fcurves:\n    for kp in fc.keyframe_points:\n        kp.interpolation = 'BEZIER'\n    fc.update()\n```"
        ),
        ex(
            "How do I add punchy weight to a character jump in Blender?",
            "Hold an **anticipation crouch** for 4–6 frames before takeoff, launch quickly with extended limbs, add a 3-frame **hang-time ease** at the apex (flat Bezier handles in Graph Editor), and compress into a deep follow-through landing pose over 4 frames before recovering."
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
    """Evaluate clarity, logical structure, original synthesis, and accuracy."""
    user_request: str = dspy.InputField()
    actual_response: str = dspy.InputField()
    transforms_notes_cleanly: bool = dspy.OutputField(desc="True if fragmented notes are synthesized into cohesive, grammatically polished prose.")
    preserves_technical_facts: bool = dspy.OutputField(desc="True if all numbers, formulas, and facts from the input are preserved accurately.")
    has_clear_structure: bool = dspy.OutputField(desc="True if organized with logical flow, clear topic sentences, and zero fluff.")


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
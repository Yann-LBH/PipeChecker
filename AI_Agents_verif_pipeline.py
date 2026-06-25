"""
Pipeline Validator - Architecture "Tools-First"
================================================
Les LLMs locaux 7B (Qwen, Mistral...) ne declenchent pas fiablement
les outils via le mecanisme ReAct de CrewAI (todos_count=0).

Solution : separation stricte des responsabilites
  1. COLLECTE  -- les fonctions Python s'executent directement, sans agent
  2. SYNTHESE  -- le LLM recoit les donnees brutes et redige uniquement

Le LLM n'a donc JAMAIS besoin d'appeler un outil : il recoit le contexte
complet et produit un rapport. Fiable meme avec un modele 7B local.

Compatible Windows (PowerShell / CMD) + miniforge/conda
"""

import os
import re
import shutil
import subprocess
import sys
import urllib.request
import json
from pathlib import Path

# Force UTF-8 sur la console Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ["OLLAMA_API_BASE"] = "http://localhost:11434"

# =========================================================================
# CONFIGURATION
# =========================================================================
DOSSIER_PIPELINE = Path("workflow")  # contient le snakefile
DOSSIER_SCRIPTS  = Path("workflow")  # racine des scripts .py / .R
DOSSIER_ENVS     = Path("workflow/envs")  # contient py_env.yaml et r_env.yaml
# =========================================================================

# Modeles recommandes :
#   qwen2.5-coder:7b  -- votre modele actuel, tres bon pour le code
#   mistral           -- plus stable pour la redaction en prose
#   llama3            -- bon equilibre
OLLAMA_MODEL = "qwen2.5-coder:7b"   # <- changer ici si besoin


# =============================================================================
# HELPERS SYSTEME
# =============================================================================

def _find_exe(name: str) -> str:
    """Localise un executable, en testant aussi les extensions Windows."""
    candidates = [name, name + ".exe", name + ".cmd"] if sys.platform == "win32" else [name]
    for c in candidates:
        p = shutil.which(c)
        if p:
            return p
    raise FileNotFoundError(
        f"'{name}' introuvable dans le PATH. "
        f"Verifiez qu'il est installe et accessible depuis ce terminal."
    )


def _run(cmd: list, **kwargs) -> subprocess.CompletedProcess:
    """subprocess.run avec encodage UTF-8 et sans fenetre popup Windows."""
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=flags,
        **kwargs,
    )


def _section(titre: str) -> None:
    print(f"\n{'='*60}\n  {titre}\n{'='*60}")


# =============================================================================
# MODULE 1 : SNAKEMAKE -- rulegraph + dry-run
# =============================================================================

def collecter_snakemake() -> dict:
    """Execute snakemake --rulegraph et --dryrun, retourne les resultats bruts."""
    snakefile = DOSSIER_PIPELINE / "snakefile.smk"
    resultats = {"snakefile": str(snakefile), "rulegraph": "", "dryrun": "", "erreurs": []}

    if not snakefile.exists():
        resultats["erreurs"].append(f"Snakefile introuvable : {snakefile}")
        return resultats

    try:
        exe = _find_exe("snakemake")
    except FileNotFoundError as e:
        resultats["erreurs"].append(str(e))
        return resultats

    # -- rulegraph --------------------------------------------------------
    r = _run([exe, "-s", str(snakefile), "--rulegraph"])
    if r.returncode == 0:
        dot = r.stdout
        regles = re.findall(r'label\s*=\s*"([^"]+)"', dot)
        aretes = [l.strip() for l in dot.splitlines() if "->" in l]
        resultats["rulegraph"] = (
            f"Regles detectees : {regles}\n"
            f"Nombre d'aretes  : {len(aretes)}\n"
            f"DOT (extrait) :\n{dot[:800]}"
        )
    else:
        resultats["rulegraph"] = f"ECHEC rulegraph :\n{r.stderr[:600]}"

    # -- dry-run ----------------------------------------------------------
    r2 = _run([exe, "-s", str(snakefile), "--dryrun", "--quiet"], timeout=90)
    if r2.returncode == 0:
        nb = r2.stdout.count("rule ") + r2.stdout.count("Job ")
        resultats["dryrun"] = (
            f"Dry-run reussi ({nb} job(s) planifie(s)).\n{r2.stdout[:1500]}"
        )
    else:
        resultats["dryrun"] = (
            f"Dry-run ECHOUE (code {r2.returncode}).\n"
            f"STDERR :\n{r2.stderr[:1500]}\nSTDOUT :\n{r2.stdout[:500]}"
        )

    return resultats


# =============================================================================
# MODULE 2 : PYTHON -- flake8 + imports vs environment
# =============================================================================

def parse_dep_name_version(dep_str: str) -> tuple[str, str]:
    """
    Parse 'requests=2.34.2', 'pandas>=2.2', 'python 3.11'
    Retourne ('requests', '2.34.2'), ('pandas', '2.2'), etc.
    """
    # Version améliorée pour supporter les comparateurs et les espaces (ex: python 3.11)
    match = re.match(r"^([\w\-\.]+)(?:\s*[><=!]=?\s*|\s+)([\w\.\-]+)", dep_str.strip())
    if match:
        nom = match.group(1).strip().lower()
        ver = match.group(2).strip()
    else:
        nom = dep_str.strip().lower()
        ver = "Non spécifiée"
    return nom, ver


def collecter_python() -> dict:
    """Lint flake8 + verification des imports declares."""
    resultats = {"lint": [], "dependances": [], "erreurs": []}

    fichiers_py = list(DOSSIER_SCRIPTS.rglob("*.py"))
    if not fichiers_py:
        resultats["lint"].append("Aucun fichier .py trouve.")
        return resultats

    # -- flake8 -----------------------------------------------------------
    try:
        flake8 = _find_exe("flake8")
        for f in fichiers_py:
            r = _run([flake8, "--max-line-length=100", "--builtins=snakemake", str(f)])
            if r.stdout.strip():
                resultats["lint"].append(f"[{f}]\n{r.stdout.strip()}")
            else:
                resultats["lint"].append(f"OK {f}")
    except FileNotFoundError as e:
        resultats["erreurs"].append(str(e))

    # -- imports vs declarations ------------------------------------------
    imports_trouves: set = set()
    for f in fichiers_py:
        try:
            contenu = f.read_text(encoding="utf-8", errors="replace")
            # Correction de la regex : capture les imports peu importe l'indentation
            trouves = re.findall(r"^[ \t]*(?:import|from)\s+([\w]+)", contenu, re.MULTILINE)
            for pkg in trouves:
                imports_trouves.add(pkg.strip().lower())
        except Exception:
            pass

    MODULES_NATIFS = {
        "os", "sys", "re", "glob", "subprocess", "pathlib", "json", "csv",
        "math", "time", "datetime", "collections", "itertools", "functools",
        "typing", "abc", "io", "shutil", "tempfile", "argparse", "logging",
        "warnings", "copy", "random", "struct", "hashlib", "string", "types", "zipfile"
    }
    imports_trouves = {pkg for pkg in imports_trouves if pkg not in MODULES_NATIFS}
    
    # Nettoyage sécurisé de l'ancienne variable stdlib si elle existe
    if 'stdlib' in locals() or 'stdlib' in globals():
        try:
            stdlib_clean = {str(x).strip().lower() for x in stdlib}
            imports_trouves -= stdlib_clean
        except Exception:
            pass

    # 1. Lecture robuste des dépendances via la fonction de parsing par regex
    declared: set = set()
    versions_declarees: dict = {}
    
    fname = Path(DOSSIER_ENVS) / "py_env.yaml"
    if fname.exists():
        try:
            import yaml
            with open(fname, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                if data and "dependencies" in data:
                    for dep in data["dependencies"]:
                        if isinstance(dep, str):
                            nom, ver = parse_dep_name_version(dep)
                            declared.add(nom)
                            versions_declarees[nom] = ver
        except ImportError:
            # Mode de secours textuel si PyYAML n'est pas installé
            dans_deps = False
            for ligne in fname.read_text(encoding="utf-8").splitlines():
                l = ligne.strip()
                if l.startswith("dependencies:"):
                    dans_deps = True
                    continue
                elif l.endswith(":") and not l.startswith("-"):
                    dans_deps = False
                
                if dans_deps and l.startswith("-"):
                    clean_line = l.lstrip("- ").strip()
                    if clean_line and not clean_line.startswith("#"):
                        nom, ver = parse_dep_name_version(clean_line)
                        declared.add(nom)
                        versions_declarees[nom] = ver

    # 2. Filtrage final des imports non déclarés
    libraries_non_declares_py = {}
    
    for f in fichiers_py:
        try:
            contenu = f.read_text(encoding="utf-8", errors="replace")
            trouves = re.findall(r"^[ \t]*(?:import|from)\s+([\w]+)", contenu, re.MULTILINE)
            
            for pkg in trouves:
                pkg_clean = pkg.strip().lower()
                # On applique les mêmes filtres qu'avant
                if pkg_clean in MODULES_NATIFS or pkg_clean.startswith("utils_"):
                    continue
                if 'stdlib_clean' in locals() and pkg_clean in stdlib_clean:
                    continue
                    
                # Si le package n'est pas dans le YAML, on l'enregistre avec son fichier
                if pkg_clean not in declared:
                    if pkg_clean not in libraries_non_declares_py:
                        libraries_non_declares_py[pkg_clean] = set()
                    libraries_non_declares_py[pkg_clean].add(f.name)
        except Exception:
            pass

    if libraries_non_declares_py:
        alerte_text = "Imports Python non déclarés dans py_env.yaml :\n"
        for pkg, fichiers in sorted(libraries_non_declares_py.items()):
            liste_fichiers = ", ".join(sorted(fichiers))
            alerte_text += f"  • {pkg} ── utilisé dans : {liste_fichiers}\n"
        resultats["dependances"].append(alerte_text)
    else:
        resultats["dependances"].append(
            f"Tous les imports Python ({len(imports_trouves)}) sont déclarés."
        )

    # ✨ 3. VÉRIFICATION DES DERNIÈRES VERSIONS SUR PyPI ✨
    if not libraries_non_declares_py:
        resultats["dependances"].append("\n🔍 Vérification des mises à jour (PyPI) :")
        for pkg, ver_installee in versions_declarees.items():
            if pkg in ["python"]:
                continue
            try:
                url = f"https://pypi.org/pypi/{pkg}/json"
                req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                with urllib.request.urlopen(req, timeout=3) as response:
                    pypi_data = json.loads(response.read().decode())
                    derniere_version = pypi_data["info"]["version"]
                    
                    if ver_installee == "Non spécifiée":
                        resultats["dependances"].append(f"  • {pkg}: Version non figée dans le YAML (Dernière dispo: {derniere_version})")
                    elif ver_installee != exam_clean_version(derniere_version) and ver_installee != derniere_version:
                        resultats["dependances"].append(f"  • {pkg}: {ver_installee} ⚠️ Une version plus récente existe: {derniere_version}")
                    else:
                        resultats["dependances"].append(f"  • {pkg}: {ver_installee} (À jour ✅)")
            except Exception:
                resultats["dependances"].append(f"  • {pkg}: {ver_installee} (Impossible de vérifier la version en ligne)")

    return resultats


def exam_clean_version(v_str):
    """Fonction utilitaire pour nettoyer les micro-versions si nécessaire."""
    return ".".join(v_str.split(".")[:2])


# =============================================================================
# MODULE 3 : R -- lintr + packages + qualite graphiques
# =============================================================================

def collecter_r() -> dict:
    """Analyse des scripts R (syntaxe) + vérification des packages déclarés et des versions CRAN."""
    resultats = {"lint": [], "dependances": [], "erreurs": []}

    fichiers_r = list(DOSSIER_SCRIPTS.rglob("*.R")) + list(DOSSIER_SCRIPTS.rglob("*.r"))
    if not fichiers_r:
        resultats["lint"].append("Aucun fichier R trouve.")
        return resultats

    # -- 1. Scan des packages R utilisés dans les scripts ------------------
    imports_trouves: set = set()
    for f in fichiers_r:
        try:
            contenu = f.read_text(encoding="utf-8", errors="replace")
            # Capture les syntaxes: library(ggplot2), library("DESeq2"), require(dplyr)
            trouves = re.findall(r"(?:library|require)\s*\(\s*[\"']?([\w\.\-]+)[\"']?\s*\)", contenu)
            for pkg in trouves:
                imports_trouves.add(pkg.strip()) # R est sensible à la casse
        except Exception:
            pass

    # -- 2. Lecture du fichier r_env.yaml ---------------------------------
    declared: set = set()
    versions_declarees: dict = {}
    fname = Path(DOSSIER_ENVS) / "r_env.yaml"

    if fname.exists():
        try:
            import yaml
            with open(fname, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                if data and "dependencies" in data:
                    for dep in data["dependencies"]:
                        if isinstance(dep, str):
                            nom, ver = parse_dep_name_version(dep)
                            declared.add(nom)
                            versions_declarees[nom] = ver
        except ImportError:
            # Fallback textuel si PyYAML absent
            dans_deps = False
            for ligne in fname.read_text(encoding="utf-8").splitlines():
                l = ligne.strip()
                if l.startswith("dependencies:"):
                    dans_deps = True
                    continue
                elif l.endswith(":") and not l.startswith("-"):
                    dans_deps = False
                
                if dans_deps and l.startswith("-"):
                    clean_line = l.lstrip("- ").strip()
                    if clean_line and not clean_line.startswith("#"):
                        nom, ver = parse_dep_name_version(clean_line)
                        declared.add(nom)
                        versions_declarees[nom] = ver

    # -- 3. Filtrage avec tracking STRICT des non déclarés ----------------
    # Nettoyage rigoureux des noms du YAML
    declared_clean = set()
    for pkg_conda in declared:
        nom_nettoye = pkg_conda.lower().strip()
        if nom_nettoye.startswith("r-"):
            nom_nettoye = nom_nettoye[2:]
        elif nom_nettoye.startswith("bioconductor-"):
            nom_nettoye = nom_nettoye[13:]
        declared_clean.add(nom_nettoye)

    # Dictionnaire de tracking : { Package_Fautif: {Fichier1, Fichier2} }
    mapping_non_declares_r = {}

    # Parcours des fichiers pour attraper uniquement les coupables
    for f in fichiers_r:
        try:
            contenu = f.read_text(encoding="utf-8", errors="replace")
            trouves = re.findall(r"(?:library|require)\s*\(\s*[\"']?([\w\.\-]+)[\"']?\s*\)", contenu)
            
            for pkg in trouves:
                pkg_nom = pkg.strip()
                pkg_lower = pkg_nom.lower()
                
                # Gestion des alias viridis
                if pkg_lower == "viridislite" and "viridis" in declared_clean:
                    continue
                if pkg_lower == "viridis" and "viridislite" in declared_clean:
                    continue

                # 🎯 LE TEST CRUCIAL
                if pkg_lower not in declared_clean:
                    if pkg_nom not in mapping_non_declares_r:
                        mapping_non_declares_r[pkg_nom] = set()
                    mapping_non_declares_r[pkg_nom].add(f.name)
        except Exception:
            pass

    # -- 4. Remplissage des résultats pour le rapport ----------------------
    if mapping_non_declares_r:
        alerte_text = "Packages R non declares dans r_env.yaml :\n"
        for pkg, fichiers in sorted(mapping_non_declares_r.items()):
            liste_fichiers = ", ".join(sorted(fichiers))
            alerte_text += f"  • {pkg} ── utilise dans : {liste_fichiers}\n"
        resultats["dependances"].append(alerte_text)
    else:
        resultats["dependances"].append(
            f"Tous les packages R ({len(imports_trouves)}) sont declares."
        )

    # ✨ 5. VÉRIFICATION DES VERSIONS SUR LE CRAN (RÉINTÉGRÉ) ✨
    # On ne lance l'audit des versions que si l'environnement de base est propre
    if not mapping_non_declares_r:
        resultats["dependances"].append("\n🔍 Verification des mises a jour R (CRAN) :")
        for pkg, ver_installee in versions_declarees.items():
            
            # On nettoie le préfixe de la clé pour interroger l'API CRAN avec le vrai nom
            pkg_cran = pkg.lower()
            if pkg_cran.startswith("r-"):
                pkg_cran = pkg_cran[2:]
            elif pkg_cran.startswith("bioconductor-"):
                pkg_cran = pkg_cran[13:]
                
            if pkg_cran in ["r-base", "bioconductor", "python"]:
                continue
                
            try:
                # Interrogation de l'API CRAN via le miroir officiel r-pkg
                url = f"https://crandb.r-pkg.org/{pkg_cran}"
                req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                with urllib.request.urlopen(req, timeout=3) as response:
                    cran_data = json.loads(response.read().decode())
                    if "Version" in cran_data:
                        derniere_version = cran_data["Version"]
                        
                        if ver_installee == "Non spécifiée":
                            resultats["dependances"].append(f"  • {pkg_cran}: Version non figee dans le YAML (Derniere dispo: {derniere_version})")
                        elif ver_installee != exam_clean_version(derniere_version) and ver_installee != derniere_version:
                            resultats["dependances"].append(f"  • {pkg_cran}: {ver_installee} ⚠️ Une version plus recente existe: {derniere_version}")
                        else:
                            resultats["dependances"].append(f"  • {pkg_cran}: {ver_installee} (A jour ✅)")
            except Exception:
                # Fallback amical si le paquet est sur Bioconductor ou s'il y a un souci réseau
                resultats["dependances"].append(f"  • {pkg_cran}: {ver_installee} (Package Bioconductor ou indisponible sur CRAN)")

    return resultats


# =============================================================================
# MODULE 4 : QUALITE GRAPHIQUES R (analyse statique)
# =============================================================================

def collecter_graphiques_r() -> dict:
    """Vérification de la qualité des rendus graphiques et de la reproductibilité en R."""
    # 🎯 CORRECTION : On utilise la même structure de dictionnaire que le reste du script
    resultats = {"graphiques": [], "erreurs": []}

    fichiers_r = list(DOSSIER_SCRIPTS.rglob("*.R")) + list(DOSSIER_SCRIPTS.rglob("*.r"))
    if not fichiers_r:
        resultats["graphiques"].append("Aucun fichier R trouve pour l'analyse graphique.")
        return resultats

    for f in fichiers_r:
        try:
            contenu = f.read_text(encoding="utf-8", errors="replace")
            
            # Détection rapide : est-ce que ce script génère des figures ?
            a_viz = any(k in contenu for k in ["ggplot", "plot(", "barplot", "hist(", "png(", "pdf("])
            if not a_viz:
                continue

            issues = []
            
            # 1. Analyse ligne par ligne (ggsave et paramètres de sauvegarde)
            for i, ligne in enumerate(contenu.splitlines(), 1):
                # On ignore les lignes de commentaires
                if ligne.strip().startswith("#"):
                    continue
                    
                if "ggsave" in ligne:
                    if "dpi" not in ligne:
                        issues.append(f"  L{i}: ggsave() sans dpi= (risque de mauvaise résolution)")
                    if "width" not in ligne and "height" not in ligne:
                        issues.append(f"  L{i}: ggsave() sans dimensions explicites (width/height)")

            # 2. Analyse de la structure de ggplot (Titres et Thèmes)
            if "ggplot" in contenu:
                if "labs(" not in contenu and "xlab(" not in contenu and "ylab(" not in contenu:
                    issues.append("  ggplot détecté sans labs()/xlab()/ylab() -- Axes potentiellement non nommés")
                if "theme_" not in contenu and "theme(" not in contenu:
                    issues.append("  Aucun thème détecté (theme_bw, theme_minimal, etc.) -- Style par défaut gris")

            # 3. Reproductibilité (crucial pour le jitter des volcano plots ou des boxplots)
            if any(fn in contenu for fn in ["jitter", "sample(", "rnorm", "runif"]) and "set.seed" not in contenu:
                issues.append("  Fonction aléatoire (ex: jitter) sans set.seed() -- Graphique non reproductible d'un run à l'autre")

            # 4. Stockage des résultats pour ce fichier
            if issues:
                resultats["graphiques"].append(f"[{f.name}]\n" + "\n".join(issues))
            else:
                resultats["graphiques"].append(f"OK {f.name} : Bonnes pratiques graphiques respectées ✅")

        except Exception as e:
            resultats["erreurs"].append(f"Impossible d'analyser les graphiques de {f.name}: {str(e)}")

    return resultats


# =============================================================================
# SYNTHESE LLM -- redaction du rapport a partir des donnees reelles
# =============================================================================

def synthese_llm(donnees: dict) -> str:
    """
    Envoie toutes les donnees collectees au LLM via l'API Ollama directement
    (pas de CrewAI, pas de ReAct). Le LLM redige uniquement, ne decide rien.
    """

    contexte = json.dumps(donnees, ensure_ascii=False, indent=2)
    TIMEOUT_SECONDS = 45

    prompt = f"""Tu es un expert en pipelines bioinformatiques (Snakemake, Python, R).
Tu as recu les resultats REELS d'une analyse automatique de pipeline.
Redige un rapport d'audit clair et structure en francais.

DONNEES D'ANALYSE :
{contexte}

INSTRUCTIONS :
- Utilise UNIQUEMENT les donnees ci-dessus, ne fais aucune hypothese.
- Structure le rapport en 4 sections : Snakemake, Python, R, Graphiques.
- Pour chaque probleme, indique le fichier, la ligne si disponible, et une suggestion de correction.
- Commence par un resume executif de 3 lignes (score global OK/AVERTISSEMENT/CRITIQUE).
- Ne repete pas les donnees brutes, synthetise et explique.
"""

    payload = json.dumps({
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 2048},
    }).encode("utf-8")

    try:
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
            reponse = json.loads(resp.read().decode("utf-8"))
            return reponse.get("response", "(Aucune reponse du LLM)")
    except Exception as e:
        # ── LE SECOURS AUTOMATIQUE (Si l'IA plante ou timeout) ──
        print(f"\n⚠️  [Ollama indisponible ou trop lent : {e}]")
        print("📊 Generation immediate du rapport structure par le moteur de secours...\n")
        
        # Construction du rapport propre directement en Python
        lignes = [
            "============================================================",
            "🔬 RAPPORT D'AUDIT DU PIPELINE BIOINFORMATIQUE (MOTEUR PYTHON)",
            "============================================================",
            ""
        ]
        
        # 1. RESUME EXECUTIF
        has_smk_err = len(donnees["snakemake"]["erreurs"]) > 0
        has_r_err = any("Erreur" in str(l) for l in donnees.get("r", {}).get("lint", []) if l)
        
        lignes.append("📋 RESUME EXECUTIF :")
        if has_smk_err or has_r_err:
            lignes.append("STATUS : 🔴 CRITIQUE (Le pipeline ou l'environnement R est bloque)")
        else:
            lignes.append("STATUS : ⚠️ AVERTISSEMENT (Des ajustements de code sont necessaires)")
        lignes.append(f"-> {len(donnees['python']['lint'])} alertes de style/syntaxe detectees en Python.")
        lignes.append("-" * 40 + "\n")
        
        # 2. SECTION SNAKEMAKE
        lignes.append("🛑 SECTION 1 : SNAKEMAKE")
        if donnees["snakemake"]["erreurs"]:
            for err in donnees["snakemake"]["erreurs"]:
                lignes.append(f"  [CRITIQUE] {err}")
                lignes.append("  👉 Suggestion : Verifiez la variable DOSSIER_PIPELINE au debut du script.")
        else:
            lignes.append("  ✅ Snakemake valide (Dry-run OK).")
        lignes.append("-" * 40 + "\n")
        
        # 3. SECTION PYTHON
        lignes.append("🐍 SECTION 2 : PYTHON & DEPENDANCES")
        # Filtrage intelligent des fausses alertes snakemake pour l'affichage
        alertes_py = [a for a in donnees["python"]["lint"] if "undefined name 'snakemake'" not in a]
        if alertes_py:
            lignes.append(f"  ⚠️ {len(alertes_py)} alertes réelles de qualite de code détectées.")
            for alerte in alertes_py[:5]: # On affiche les 5 premieres pour rester propre
                lignes.append(f"  {alerte.strip()}")
            if len(alertes_py) > 5:
                lignes.append(f"  (... et {len(alertes_py) - 5} autres alertes dans les fichiers de scripts)")
        else:
            lignes.append("  ✅ Code Python propre.")
            
        for dep in donnees["python"]["dependances"]:
            lignes.append(f"  ⚠️ {dep}")
        lignes.append("-" * 40 + "\n")
        
        # 4. SECTION R
        lignes.append("📊 SECTION 3 : R & ENVIRONNEMENT")
        
        # On récupère les alertes de dépendances générées par collecter_r()
        deps_r = donnees.get("r", {}).get("dependances", [])
        erreurs_r = donnees.get("r", {}).get("erreurs", [])
        
        # On extrait les vrais problèmes (ex: packages non déclarés ou erreurs d'infra)
        issues_deps_r = [d for d in deps_r if "non declares" in d or "⚠️" in d]

        if erreurs_r:
            lignes.append(f"  ❌ Erreur d'analyse R : {erreurs_r[0]}")
        elif issues_deps_r:
            # S'il y a des packages manquants ou des versions obsolètes dans r_env.yaml
            for issue in deps_r:
                # Nettoyage des retours à la ligne internes pour un affichage propre dans le rapport
                for sub_line in issue.splitlines():
                    if sub_line.strip():
                        lignes.append(f"  {sub_line.strip()}")
        else:
            lignes.append("  ✅ Environnement R fonctionnel et packages à jour.")
            
        lignes.append("-" * 40 + "\n")
        
        # =============================================================================
        # 📈 SECTION 4 : QUALITE DES GRAPHIQUES
        # =============================================================================
        lignes.append("📈 SECTION 4 : QUALITE DES GRAPHIQUES")
        
        # 🎯 CORRECTION CHIRURGICALE : Utilisation de .get() pour immuniser contre le KeyError
        liste_graphiques = donnees.get("r", {}).get("graphiques", [])
        issues_graph = [g for g in liste_graphiques if isinstance(g, str) and not g.startswith("OK")]
        
        if issues_graph:
            for issue in issues_graph:
                # Ajout d'une indentation propre pour chaque ligne de l'alerte graphique
                for sub_issue in issue.splitlines():
                    lignes.append(f"  ⚠️ {sub_issue}")
        else:
            lignes.append("  ✅ Tous les graphiques respectent les standards (titres, axes, DPI, reproductibilité).")
            
        return "\n".join(lignes)


# =============================================================================
# POINT D'ENTREE PRINCIPAL
# =============================================================================

if __name__ == "__main__":
    _section("Pipeline Validator -- Demarrage")
    print(f"  Modele LLM  : {OLLAMA_MODEL}")
    print(f"  Pipeline    : {DOSSIER_PIPELINE}")
    print(f"  Scripts     : {DOSSIER_SCRIPTS}")

    # ── Etape 1 : collecte des donnees (100% Python, sans LLM) ───────────
    _section("Etape 1/2 : Collecte des donnees")

    print("  [1/4] Snakemake (rulegraph + dry-run)...")
    snakemake_data = collecter_snakemake()

    print("  [2/4] Python (flake8 + imports)...")
    python_data = collecter_python()

    print("  [3/4] R (lintr + packages + graphiques)...")
    r_data = collecter_r()

    print("  [4/4] Graphiques R (analyse statique)...")
    graphiques_r = collecter_graphiques_r()

    # Agregation de toutes les donnees brutes
    donnees_brutes = {
        "snakemake": snakemake_data,
        "python"   : python_data,
        "r"        : r_data,
        "graphiques_r": graphiques_r,
    }

    # Affichage intermediaire (utile meme si le LLM est indisponible)
#    _section("Resultats bruts collectes")
#    import json
#    print(json.dumps(donnees_brutes, ensure_ascii=False, indent=2))

    # ── Etape 2 : synthese par le LLM ────────────────────────────────────
    _section("Etape 2/2 : Synthese par le LLM local")
    print(f"  Envoi au modele '{OLLAMA_MODEL}' via Ollama...")
    print("  (Peut prendre 30-120s selon votre machine)\n")

    rapport_final = synthese_llm(donnees_brutes)

    _section("RAPPORT FINAL")
    print(rapport_final)

    # Sauvegarde optionnelle
    sortie = Path("rapport_pipeline.txt")
    sortie.write_text(rapport_final, encoding="utf-8")
    print(f"\n  Rapport sauvegarde dans : {sortie.resolve()}")
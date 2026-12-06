"""Package the second experiment; exclude binaries, caches and obsolete reports."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
import re

ROOT=Path(__file__).resolve().parent
LAB=ROOT/'lab'
DEST=ROOT/'verified-lab-ea-2026.zip'


def included(path):
    rel=path.relative_to(LAB)
    if any(p in {'__pycache__','.cache','build','.venv'} for p in rel.parts):return False
    if rel.parts[0]=='CVRP':return path.suffix in {'.py','.cpp','.xml','.pdf'}
    if rel.parts[0]=='checks':return path.suffix in {'.py','.txt'}
    if rel.parts[0]=='experiments':return path.name in {'revised.py','audit_revised.py'}
    if rel.parts[0]=='results_v2':return path.suffix in {'.json','.csv','.png','.txt'}
    if rel.parts[0]=='report':return path.name in {
        'Report_revised.tex','Report_revised.pdf','Report_revised.bbl','make_revised_report.py',
        'Assignment_26_27.tex','bibliography.bib','llncs.cls','splncs04.bst','identity.json',
        'graph-example.png'}
    return str(rel) in {'README.md','REPRODUCE_V2.md','setup.py','pyproject.toml'}


def report_dependencies():
    """Resolve the local figures, bibliography and styles used by both TeX files."""
    dependencies=set()
    for name in ['Report_revised.tex','Assignment_26_27.tex']:
        tex=LAB/'report'/name
        source=tex.read_text(encoding='utf-8')
        for target in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',source):
            path=(tex.parent/target).resolve()
            if not path.suffix:
                path=next((path.with_suffix(ext) for ext in ['.pdf','.png','.jpg','.jpeg','.eps']
                           if path.with_suffix(ext).is_file()),path)
            dependencies.add(path)
        for command,suffix in [('bibliography','.bib'),('bibliographystyle','.bst'),('documentclass','.cls')]:
            for value in re.findall(r'\\'+command+r'(?:\[[^\]]*\])?\{([^}]+)\}',source):
                for target in value.split(','):
                    dependencies.add((tex.parent/(target.strip()+suffix)).resolve())
    for path in dependencies:
        if not path.is_file():raise RuntimeError(f'Missing report dependency: {path}')
    return dependencies


def main():
    required=[LAB/'report/Report_revised.pdf',LAB/'results_v2/comparisons.csv',
              LAB/'checks/audit-revised.txt']
    if not all(p.exists() for p in required):raise RuntimeError('Report or final audit missing')
    files={f'lab-ea-2026/lab/{p.relative_to(LAB)}':p for p in LAB.rglob('*') if p.is_file() and included(p)}
    dependencies=report_dependencies()
    if not dependencies.issubset({p.resolve() for p in files.values()}):
        raise RuntimeError('The archive filter omits a required report dependency')
    for name in ['ROADMAP.md','STEP-02-FOUNDATION.md','ALGORITHM-REVIEW.md','FINAL-RESULTS.md','package_verified.py']:
        p=ROOT/name
        if p.exists():files[f'lab-ea-2026/{name}']=p
    manifest={name:hashlib.sha256(p.read_bytes()).hexdigest() for name,p in files.items()}
    with ZipFile(DEST,'w',ZIP_DEFLATED,compresslevel=7) as archive:
        for name,p in sorted(files.items()):archive.write(p,name)
        archive.writestr('lab-ea-2026/SHA256.json',json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    with ZipFile(DEST) as archive:
        assert archive.testzip() is None
        for name,digest in manifest.items():
            assert hashlib.sha256(archive.read(name)).hexdigest()==digest
    print(f'PASS: {len(files)} files, {DEST.stat().st_size} bytes; ZIP CRC and SHA-256 verified.')
    print(f'PASS: all {len(dependencies)} local report dependencies included (figures, bibliography and styles).')
    print(DEST)


if __name__=='__main__':main()

"""Small strict ASCII reader for generated serial uniform cavity cases."""
import re
import numpy as np


def field(path, count, components=1):
    text = path.read_text()
    if not re.search(r'format\s+ascii\s*;', text):
        raise ValueError(f'Only ASCII fields are supported: {path}')
    text = re.sub(r'/\*.*?\*/|//[^\n]*', '', text, flags=re.S)
    match = re.search(r'internalField\s+nonuniform\s+List<\w+>\s+(\d+)\s*\((.*?)\)\s*;', text, re.S)
    if match:
        values = np.fromstring(match[2].replace('(', ' ').replace(')', ' '), sep=' ')
        if int(match[1]) != count or values.size != count * components:
            raise ValueError(f'Unexpected field size: {path}')
        result = values.reshape(count, components)
    else:
        match = re.search(r'internalField\s+uniform\s+([^;]+);', text)
        if not match:
            raise ValueError(f'Missing internalField: {path}')
        value = np.fromstring(match[1].strip(' ()\n'), sep=' ')
        if value.size != components:
            raise ValueError(f'Unexpected uniform value: {path}')
        result = np.tile(value, (count, 1))
    if not np.isfinite(result).all():
        raise ValueError(f'Nonfinite values: {path}')
    return result if components > 1 else result[:, 0]


def header(name):
    return f'FoamFile {{ version 2.0; format ascii; class dictionary; object {name}; }}\n'


def control(case, start, end, steps, dt):
    # OpenFOAM restores the cumulative step index from uniform/time on restart.
    # Write at the upcoming final index, even when segment length/steps change.
    previous_index=0
    for candidate in case.iterdir():
        try:matches=candidate.is_dir() and abs(float(candidate.name)-start)<1e-8
        except ValueError:continue
        if matches and (candidate/'uniform/time').exists():
            match=re.search(r'\bindex\s+(\d+)\s*;', (candidate/'uniform/time').read_text())
            if match:previous_index=int(match[1])
    (case/'system/controlDict').write_text(header('controlDict') + f'''
application icoFoam;
startFrom latestTime;
startTime {start:.12g};
stopAt endTime;
endTime {end:.12g};
deltaT {dt:.12g};
writeControl timeStep;
writeInterval {previous_index+steps};
purgeWrite 0;
writeFormat ascii;
writePrecision 12;
writeCompression off;
timeFormat general;
timePrecision 12;
runTimeModifiable false;
''')


def generate(case, cfg, re_value, n):
    U, L, z = (cfg['fluid'][k] for k in ('U', 'L', 'thickness'))
    p = case/'system/blockMeshDict'
    p.write_text(header('blockMeshDict') + f'''
scale 1;
vertices ((0 0 0) ({L} 0 0) ({L} {L} 0) (0 {L} 0)
          (0 0 {z}) ({L} 0 {z}) ({L} {L} {z}) (0 {L} {z}));
blocks (hex (0 1 2 3 4 5 6 7) ({n} {n} 1) simpleGrading (1 1 1));
edges ();
boundary (
 movingWall {{ type wall; faces ((3 7 6 2)); }}
 fixedWalls {{ type wall; faces ((0 4 7 3) (2 6 5 1) (1 5 4 0)); }}
 frontAndBack {{ type empty; faces ((0 3 2 1) (4 5 6 7)); }}
);
''')
    p = case/'constant/transportProperties'
    p.write_text(header('transportProperties') + f'nu [0 2 -1 0 0 0 0] {U*L/re_value:.14g};\n')
    p = case/'0/U'
    p.write_text(re.sub(r'value\s+uniform\s+\([^)]*\);', f'value uniform ({U} 0 0);', p.read_text()))
    # Tighten algebraic tolerance so the steady test resolves real field changes.
    p = case/'system/fvSolution'
    p.write_text(re.sub(r'tolerance\s+[\deE.+-]+;', 'tolerance 1e-9;', p.read_text()))
    pressure_solver(case,cfg['solver'].get('pressure_solver','PCG'))


def pressure_solver(case,method):
    if method not in ('PCG','GAMG'):
        raise ValueError('Supported pressure solvers: PCG or GAMG')
    path=case/'system/fvSolution'
    text=path.read_text()
    if method=='GAMG':
        replacement='''p
    {
        solver GAMG;
        tolerance 1e-9;
        relTol 0.05;
        smoother GaussSeidel;
        cacheAgglomeration true;
        agglomerator faceAreaPair;
        nCellsInCoarsestLevel 20;
        nPreSweeps 0;
        nPostSweeps 2;
        nFinestSweeps 2;
    }'''
        text,count=re.subn(r'\bp\s*\{[^{}]*\}',replacement,text,count=1)
        if count!=1:raise ValueError('Missing pressure solver dictionary')
        path.write_text(text)

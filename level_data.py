import ast
import os
import tempfile
from pathlib import Path
from pprint import pformat

lvls = []

lvl1 = ['                                                                      ', '                                                                      ', 'XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX', 'X                                                                    X', 'X                                                                    X', 'X                                                                    X', 'X                                                                   XX', 'X                                                                  XX ', 'XX                                                                XX  ', ' XX                                                               X   ', '  XX                                                              X   ', '   X                                                              X   ', '   X                                                              X   ', '   X                                                              X   ', '   X                                                              X   ', '   X                                                              X   ', '   X                                                              X   ', '   X                                                              X   ', '   X                                                              X   ', '   X                                                              X   ', '   X                                                              X   ', '   X                                                              X   ', '   X                                                              X   ',
        '   X                             T                                X   ', '   X                                                              X   ', '   X                      XXXXXXXXXXXXXXXX                        X   ', '   X                      X              X                        X   ', '   X                      XX            XX                        X   ', '   X                       XXXXXXXXXXXXXX                         X   ', '   X                                                              X   ', '   X                                                              X   ', '   X                                                  XXXXXXXXXXXXX   ', '   X                                                  X               ', '   X                                                  X               ', '   X                                                  X               ', '   X                                                  X               ', '   X                                                  X               ', '   X   P            XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX               ', '   X               XX                                                 ', '   XXXXXXXXXXXXXXXXX                                                  ', '                                                                      ', '                                                                      ', '                                                                      ', '                                                                      ', '                                                                      ', '                                                                      ']

lvl2 = {'tiles': ['',
           '',
           '',
           '',
           '                                                   XXXXXX',
           '                                                        XX',
           '                                                         XXX',
           '                                                          XX',
           '                                                           XX',
           '                                                            X',
           '            X                                               X',
           '                                                            X',
           '                                                            X',
           '  D                                                         X',
           '  D                               T                         X',
           '  D                          XXXXXXXXXXXXXXXXXXXA           X',
           '  D                          X     XXXX      XXXXA          X',
           '  D                          XX               XXXXA         X',
           '  D                          X                 XXXX         X',
           '  D                          X                    X         X',
           '  D                          XXXXX              XXX         X',
           '  D                              X                X         X',
           '  D                              XX              XX         X',
           ' D                             X XX             XXX         X',
           '  D                              XX              XX         X',
           '  D                              X               XX         X',
           '  DD DD                          X                X         X',
           '  DDDD DDDDDDDDDDDD              X               XX         X',
           '  D               DDDDD          X                X         X',
           '  D                   DDDD       X              XXC         X',
           '  D                       DDDDDDDXXXXXXXX       XX          X',
           '  D                              XXXXXXXXXXXXXXXC           X',
           '  D                                                         X',
           '  D                                                         X',
           '  D                                                         X',
           '  D                                                         X',
           'XXXXXXXXX                                                   X',
           ' X     XX                                                   X',
           '       XX                                                   X',
           '       XX     P                                           BXX',
           '       XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX'],
 'objects': [{'type': 'saw', 'x': 59, 'y': 39, 'size': 4},
             {'type': 'saw', 'x': 34, 'y': 39, 'size': 4},
             {'type': 'saw', 'x': 46, 'y': 32, 'size': 4},
             {'type': 'saw', 'x': 59, 'y': 27, 'size': 4},
             {'type': 'saw', 'x': 51, 'y': 18, 'size': 4},
             {'type': 'saw', 'x': 41, 'y': 14, 'size': 4}]}

lvl3 = ['                                                                      ', '                                                                      ', 'XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX', 'X                                                                    X', 'X                                                                    X', 'X                                                                    X', 'X        XXXXXX                                        XXXX          X', 'X       XX   XXDDD                                     XXXXX         X', 'X      XX    X   DD                                 DDD  X XXXX      X', 'X      X    XX    DD                               DD    X    XX     X', 'X     XX    X      D                               D     X     X     X', 'X     X     X      D                               D     X     X     X', 'X    XX     X      D                               D     X     X     X', 'X    X      X      D                               D     X     X     X', 'X   XX      X     DD                               DD    X     X     X', 'X   X       X    DD                                 D    X     XXXXX X', 'X  XX       XX   D                                  D    X         XXX', 'X  X         XXXXX                                  XXXXXX          XX', 'X  X             X                                  X                 ', 'X XX             X                                  X                 ', 'XXX              X                                  X                 ', '                 X                                  X                 ', '                 X                                  X                 ',
        '                 X                                  X                 ', '                XX                                  X                 ', '                XX                                  XX                ', '            XXXXX                                    XXXXX            ', '          XX                                             XXX          ', '          X                                                X          ', '          X                                                X          ', '          X                                                X          ', '          X                                                X          ', '          X                                                X          ', '          X                                                X          ', '          X                                                X          ', '          X                                                X          ', '          X    P                                       T   X          ', '          X                                                X          ', '          XXXXXXXXXXXX                          XXXXXXXXXXXX          ', '                     X                          X                     ', '                    XX                          XX                    ', '                    X                            X                    ', '                    X                            X                    ', '                    X                            X                    ', '                    X                            X                    ', '                    X                            X                    ']

lvl4 = ['                                                                      ',
        '                         XXXXXXXXXXXXXXXXXXX                          ',
        '                         X                 X                          ',
        '                         X                 X                          ',
        '                         X                 X                          ',
        '                         X         T       X                          ',
        '                         X     XXXXXXX     X                          ',
        '                         X     XXXXXXX     X                          ',
        '                         X                 X                          ',
        '                         X                 X                          ',
        '                         X                 X                          ',
        '                         X        XX  XX   X                          ',
        '                         X    XX  XX  XX   X                          ',
        '                         X    XX  XX  XX   X                          ',
        '                         X    XX  XX  XX   X                          ',
        '                         X    XX  XX  XX   X                          ',
        '                         X    XX  XX  XX   X                          ',
        '                         X    XX  XX  XX   X                          ',
        '                         X    XX  XX  XX   X                          ',
        '                         X    XX  XX  XX   X                          ',
        '                         X    XX  XX  XX   X                          ',
        '                         X    XX  XX  XX   X                          ',
        '                         X    XX  XX  XX   X                          ',
        '                         X    XX  XX  XX   X                          ',
        '                         X    XX  XX  XX   X                          ',
        '                         X    XX  XX  XXXXXX                          ',
        '                         X    XX  XX  XXXXXX                          ',
        '                         X                 X                          ',
        '                         X                 X                          ',
        '                         X   XXXXXXXXXXXXXXX                          ',
        '                         X   X                                        ',
        '                         X   X                                        ',
        '                         X   X XXXXXXXXXXXXXX                         ',
        '                         X   X X            X                         ',
        '                         X   X X            X                         ',
        '                         X   X X            X                         ',
        '                         X   XXX  XXXXXXX   X                         ',
        '                         X        X     X   X                         ',
        '                         X        X     X   X                         ',
        '                         X        X     X   X                         ',
        '                         XXXXXXXXXX     X   X                         ',
        '                           XXXXXXXXXXXXXX   X                         ',
        '                          XX                X                         ',
        '                          XX P              X                         ',
        '                          XX                X                         ',
        '                          XXXXXXXXXXXXXXXXXXX                         ']

lvl5 = ['                XXXXXXXXXXXXXXXXXXXXXXXXXXXXX                         ', '                X                           XX                        ', '                X                            X                        ', '                X                            X                        ', '                X                          T X                        ', '                X                            X                        ', '                X                         XXXX                        ', '                X                      XXXX                           ', '                X                     XX                              ', '                X                     X                               ', '                X           XXXX      X                               ', '                X           X         X                               ', '                X           X         X                               ', '                X           XXXX      X                               ', '                X           X  X      X                               ', '                X           XX X      X                               ', '                X            X X      X                               ', '                X            XXX      X                               ', '                X              X      X                               ', '                X                     X                               ', '                X                     X                               ', '                X                     X                               ', '                X                     X                               ',
        '                X                     XXXXXXXX                        ', '                X                            X                        ', '                X                            X                        ', '                X                            X                        ', '                X                  XXXXXXX   X                        ', '                X                     X  X   X                        ', '                X                     XX X   X                        ', '                X                      XXX   X                        ', '                X                            X                        ', '                X                            X                        ', '                X                            X                        ', '                X                            X                        ', '                X                            X                        ', '                X                            X                        ', '                XX                           X                        ', '                 XX                          X                        ', '                  X                          X                        ', '                  X                          X                        ', '                  XXXX                       X                        ', '                     XXXXXX                  X                        ', '                       X P                   X                        ', '                       X                     X                        ', '                       XXXXXXXXXXXXXXXXXXXXXXX                        ']

lvl6 = ['                                                                      ', '                                                                      ', '                                                                      ', '                       XXXXXXXXXXXXXXXXXXXXXXXXXX                     ', '                      XX                        X                     ', '                     XX                         X                     ', '                     X                          X                     ', '                     X                          X                     ', '                     X           DDDDD          X                     ', '                     X          DD   DD         X                     ', '                     X  T       D     D         X                     ', '                     XX         D     D         X                     ', '                      XXXXXXXXXXXXXXXXXXX       X                     ', '                                        X       X                     ', '                                       XX       X                     ', '                                      XX        X                     ', '                     XXXXXXXXXXXXXXXXXX         X                     ', '                     X                          X                     ', '                     X                          X                     ', '                     X                          X                     ', '                     X                          X                     ', '                     X                     DDD  X                     ', '                     X                     D D  X                     ',
        '                     X        XXXXXXXXXXXXXXXXXXX                     ', '                     X        XX                                      ', '                     X         XXXXXXXXXXXXXXXXXX                     ', '                     X                          X                     ', '                     X                          X                     ', '                     X                          X                     ', '                     X                          X                     ', '                     X                          X                     ', '                     X                          X                     ', '                     X              DDD         X                     ', '                     X             D  D         X                     ', '                     XXXXXXXXXXXXXXXXXXXX       X                     ', '                                       XX       X                     ', '                       XXXXXXXXXXXXXXXXX        X                     ', '                      XX                        X                     ', '                     XX                         X                     ', '                     X                          X                     ', '                     X                          X                     ', '                     X  P                       X                     ', '                     X                         XX                     ', '                     XXXXXXXXXXXXXXXXXXXXXXXXXXX                      ', '                                                                      ', '                                                                      ']

lvl7 = ['  XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX  ', '  X                                                                X  ', '  X                                                                X  ', '  X                                                                X  ', '  X                                                                X  ', '  X                                                                X  ', '  X                                                                X  ', '  X                                                                X  ', '  X                                                            T   X  ', '  X                                                                X  ', '  X                                        XXXXX             XXXXXXX  ', '  X                                       XX   X             X        ', '  X                                      XX    X             X        ', '  X                   DDXXXXXXXXXXXXXXXXXX     X             X        ', '  X                  D                         X             X        ', '  X                  D                         X             X        ', '  X                  D                         X             X        ', '  X                  X    XXXXXXXXXXXXXXXXX    X             X        ', '  X                  X   XX               XX  XX             X        ', '  X                  X   X                 X  X             XX        ', '  X                  X   X                 X  X          XXXX         ', '  X                  X   X                 X  X          X            ', '  X                  X   X                 X  X          X            ',
        '  X                  X   X                 X  X       DDDX            ', '  X                  X   X                 X  X      DD  X            ', '  X                  X   X       XXX       X  X      D   X            ', '  X                  X   X     DDX XX      X  X      D   X            ', '  X                  X   X    D  X  XX     X  X      D   X            ', '  X                  X   X    D  X   X     X  X      D   X            ', '  X                  X   X    D  X   X     X  X       XXXX            ', '  X                  X   X    D  X   X     X  X       X               ', '  X                  X   X    D  X   X     X  X       X               ', '  X                  X   X     DDX   X     X  X       X               ', '  X                  X   X       X   X     X XX       X               ', '  X                  X   X       X   X     XXX        X               ', '  X                  X   X       X   X     XX         X               ', '  X                  X   X       X   X                X               ', '  X                  X  XX       X   X                X               ', '  X                  XXXX        X   X                X               ', '  X                              X   X                X               ', '  X                              X   X                X               ', '   X                             X   X                X               ', '   XX                           XX   XX              XX               ', '    X     P                    X      XXXXXXXXXXXXXXXX                ', '    X                         XX                                      ', '    XXXXXXXXXXXXXXXXXXXXXXXXXXXX                                      ']

lvl8 = ['                                                                      ', '                                                                      ', '                                                                      ', '           XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX           ', '           X                                              X           ', '            X                                            X            ', '             X                                           X            ', '             X                                           X            ', '             X                                           X            ', '          XXXX                                           XXX          ', '          X                                                X          ', '          X                                                X          ', '       XXXX                                                XXXXX      ', '      XX                                                       X      ', '   XXXX                                                        XXXXX  ', '  XX                                                               XX ', ' XX                            XXXXXXXXX                            X ', ' X                             X       X                            X ', ' X                             X       X                            X ', ' X                             X       X                            X ', ' X                             X       X                            X ', ' X                             X       X                            X ', ' X                             X       X                            X ',
        ' X                             X       X                            X ', ' X                             X       X                            X ', ' X                             X       X                            X ', ' X                             X       X                            X ', ' X                             X       X                            X ', ' X   P                         X       X                         T  X ', ' X                             X       X                            X ', ' XXXXXX                        X       X                        XXXXX ', '  XXXXX                        X       X                        XXXXX ', ' XX  DD                        XX     XX                      DDDD  X ', ' X  D  DD DDD  DDD DDD   DD  DD X     XDD  DDD      DDDD  DD  D   D X ', ' XXD     D   DD   D   DDD  DD DD         D D  DDDDDDD   DD  DD     XX ', '                                          D                           ', '                                                                      ', '                                                                      ', '                                                                      ', '                                                                      ', '                                                                      ', '                                                                      ', '                                                                      ', '                                                                      ', '                                                                      ', '                                                                      ']

lvls.append(lvl1)  # Done
lvls.append(lvl2)  # Done
lvls.append(lvl3)  # Done
lvls.append(lvl4)  # Done
lvls.append(lvl5)  # Done
lvls.append(lvl6)  # Done
lvls.append(lvl7)  # Done
lvls.append(lvl8)  # Done


def save_level(level_number, level_data):
    if not isinstance(level_number, int) or not 1 <= level_number <= len(lvls):
        raise ValueError(f"Level number must be between 1 and {len(lvls)}")

    level_name = f'lvl{level_number}'
    source_path = Path(__file__)
    source_bytes = source_path.read_bytes()
    newline = '\r\n' if b'\r\n' in source_bytes else '\n'
    source = source_bytes.decode('utf-8')
    module = ast.parse(source)
    assignment = next(
        (
            node for node in module.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == level_name for target in node.targets)
        ),
        None,
    )
    if assignment is None:
        raise RuntimeError(f"Could not find {level_name} in {source_path}")

    lines = source.splitlines()
    replacement = f'{level_name} = {pformat(level_data, width=100, sort_dicts=False)}'
    lines[assignment.lineno - 1:assignment.end_lineno] = replacement.splitlines()
    updated_source = newline.join(lines) + newline

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w',
            encoding='utf-8',
            newline='',
            dir=source_path.parent,
            prefix=f'.{source_path.name}.',
            suffix='.tmp',
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(updated_source)
        os.replace(temp_path, source_path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()

    globals()[level_name] = level_data
    lvls[level_number - 1] = level_data


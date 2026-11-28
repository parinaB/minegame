"""Phase 1: Propositional Logic Knowledge Base and Inference Engine.

Operation Dead Drop - Level 1 Implementation.

This module implements:
1. 8x8 Grid Knowledge Representation.
2. Knowledge Base tracking:
   - Visited cells
   - Proven safe cells
   - Proven mine cells
   - Sensor observations (history of tremor, signal, results)
   - Possible file locations (candidate file cells)
3. Propositional Logic Rules:
   - Tremor physics: T(r,c) <=> OR_{n in N(r,c)} M(n)
   - No Tremor physics: ~T(r,c) => AND_{n in N(r,c)} ~M(n)
   - Tremor disambiguation: T(r,c) and 3 safe neighbours => 4th neighbour is a mine
   - Mine & File mutual exclusion: ~M(r,c) | ~F(r,c)
   - Signal constraints: STRONG (Manhattan 1), WEAK (Manhattan 2), NONE (Manhattan >= 3)
   - Base clearance: (1,1), (1,2), (2,1) are unconditionally clear
4. Dual Inference Engine:
   - Forward Inference: Incremental Unit Propagation upon sensor percept updates
   - Reverse Inference: Complete DPLL refutation solver for KB |= Query
5. Comprehensive Proof Traces explaining every deduction in human-readable terms.
"""

from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple
from sim import SIZE, MP, neighbours, manhattan


class Literal:
    """A propositional literal: an atom or its negation.
    
    Attributes:
        name: String identifier (e.g., 'M_1_2' for mine at (1,2)).
        positive: True for atom, False for negated atom (~atom).
    """
    __slots__ = ("name", "positive")

    def __init__(self, name: str, positive: bool = True):
        self.name = name
        self.positive = positive

    def negate(self) -> "Literal":
        """Returns the negation of this literal."""
        return Literal(self.name, not self.positive)

    def __eq__(self, other) -> bool:
        return isinstance(other, Literal) and self.name == other.name and self.positive == other.positive

    def __hash__(self) -> int:
        return hash((self.name, self.positive))

    def __repr__(self) -> str:
        return f"{self.name}" if self.positive else f"~{self.name}"


Clause = FrozenSet[Literal]


class PropositionalKB:
    """Propositional Logic Knowledge Base for an 8x8 minefield battlefield.
    
    Maintains grid state, clauses in Conjunctive Normal Form (CNF),
    and supports both Forward Inference (Unit Propagation) and
    Reverse Inference (DPLL Refutation).
    """

    def __init__(self, size: int = SIZE):
        self.size = size

        # 1. State Tracking Containers
        self.visited_cells: Set[Tuple[int, int]] = set()
        self.proven_safe: Set[Tuple[int, int]] = set()
        self.proven_mines: Set[Tuple[int, int]] = set()
        self.possible_file_locations: Set[Tuple[int, int]] = set()
        self.sensor_observations: Dict[Tuple[int, int], Dict[str, Any]] = {}

        # 2. Logic Representation (CNF clauses and unique symbols)
        self.clauses: Set[Clause] = set()
        self.symbols: Set[str] = set()

        # 3. Proof Traces (maps fact string to human-readable justification)
        self.proof_traces: Dict[str, str] = {}

        # Initialize base domain knowledge
        self._init_domain_axioms()

    # ---- Backward-compatibility Property Aliases ---------------------
    @property
    def confirmed_safe(self) -> Set[Tuple[int, int]]:
        return self.proven_safe

    @property
    def confirmed_mines(self) -> Set[Tuple[int, int]]:
        return self.proven_mines

    @property
    def candidate_file_cells(self) -> Set[Tuple[int, int]]:
        return self.possible_file_locations

    # ---- Symbol Naming Helpers ----------------------------------------
    @staticmethod
    def mine_sym(r: int, c: int) -> str:
        """Returns proposition symbol for Mine at (row, col)."""
        return f"M_{r}_{c}"

    @staticmethod
    def file_sym(r: int, c: int) -> str:
        """Returns proposition symbol for File at (row, col)."""
        return f"F_{r}_{c}"

    @staticmethod
    def tremor_sym(r: int, c: int) -> str:
        """Returns proposition symbol for Tremor at (row, col)."""
        return f"T_{r}_{c}"

    # ---- Domain Initialization ---------------------------------------
    def _init_domain_axioms(self):
        """Initializes guaranteed facts and physics constraints of the battlefield."""
        # 1. Base Clearance Axiom:
        # Mission Point (1,1) and neighbours (1,2), (2,1) are guaranteed clear of mines and file.
        base_clear = [MP, (1, 2), (2, 1)]
        for r, c in base_clear:
            self.tell_fact(self.mine_sym(r, c), is_true=False,
                           justification=f"Mission base clearance: cell ({r}, {c}) is unconditionally safe.")
            self.tell_fact(self.file_sym(r, c), is_true=False,
                           justification=f"Mission base clearance: cell ({r}, {c}) cannot contain the classified file.")
            self.proven_safe.add((r, c))

        # 2. Mutual Exclusion Axiom:
        # A cell cannot contain both a mine and a file: ~M(r,c) | ~F(r,c)
        for r in range(1, self.size + 1):
            for c in range(1, self.size + 1):
                mut_ex_clause = frozenset([
                    Literal(self.mine_sym(r, c), False),
                    Literal(self.file_sym(r, c), False)
                ])
                self.tell(mut_ex_clause)

        # 3. Possible File Locations:
        # Any cell except the base clearance cells could initially contain the file.
        self.possible_file_locations = {
            (r, c)
            for r in range(1, self.size + 1)
            for c in range(1, self.size + 1)
            if (r, c) not in base_clear
        }

    # ---- Adding Knowledge (TELL) --------------------------------------
    def tell(self, clause: Clause):
        """Adds a CNF clause to the Knowledge Base."""
        if not clause:
            return
        self.clauses.add(clause)
        for lit in clause:
            self.symbols.add(lit.name)

    def tell_fact(self, symbol: str, is_true: bool = True, justification: str = ""):
        """Adds a unit clause representing a known fact and records its justification."""
        lit = Literal(symbol, is_true)
        self.tell(frozenset([lit]))
        if justification:
            self.proof_traces[repr(lit)] = justification

    # ---- Sensor Observations & Forward Inference ---------------------
    def tell_percept(self, pos: Tuple[int, int], tremor: bool, signal: str, last_result: str = "OK"):
        """Ingests new sensor percepts and triggers forward inference."""
        r, c = pos
        self.visited_cells.add(pos)
        self.proven_safe.add(pos)

        # Store observation history
        self.sensor_observations[pos] = {
            "tremor": tremor,
            "signal": signal,
            "last_result": last_result
        }

        # Step pos itself is definitely safe
        self.tell_fact(self.mine_sym(r, c), is_true=False,
                       justification=f"Agent visited cell ({r}, {c}) safely; cell is confirmed safe.")

        nbrs = neighbours(pos)

        # Rule 1: Tremor Physics
        # If Tremor is False, ALL adjacent neighbours are proven SAFE (Forward Inference)
        if not tremor:
            for nr, nc in nbrs:
                lit_sym = self.mine_sym(nr, nc)
                self.proven_safe.add((nr, nc))
                self.tell_fact(
                    lit_sym, is_true=False,
                    justification=f"Cell ({nr}, {nc}) is SAFE: Tremor=False observed at adjacent cell ({r}, {c})."
                )
        else:
            # Tremor is True: At least one adjacent neighbour has a mine:
            # (M_n1 | M_n2 | ... | M_nk)
            mine_lits = [Literal(self.mine_sym(nr, nc), True) for nr, nc in nbrs]
            self.tell(frozenset(mine_lits))

        # Rule 2: Signal Constraints for Classified File Location
        if signal == "STRONG":
            # File is exactly Manhattan distance 1 away
            d1_cells = {
                (r2, c2)
                for r2 in range(1, self.size + 1)
                for c2 in range(1, self.size + 1)
                if manhattan(pos, (r2, c2)) == 1
            }
            self.possible_file_locations.intersection_update(d1_cells)
            for r2 in range(1, self.size + 1):
                for c2 in range(1, self.size + 1):
                    if manhattan(pos, (r2, c2)) != 1:
                        self.tell_fact(
                            self.file_sym(r2, c2), is_true=False,
                            justification=f"Cell ({r2}, {c2}) cannot contain file: STRONG signal at ({r}, {c}) requires Manhattan distance 1."
                        )

        elif signal == "WEAK":
            # File is exactly Manhattan distance 2 away
            d2_cells = {
                (r2, c2)
                for r2 in range(1, self.size + 1)
                for c2 in range(1, self.size + 1)
                if manhattan(pos, (r2, c2)) == 2
            }
            self.possible_file_locations.intersection_update(d2_cells)
            for r2 in range(1, self.size + 1):
                for c2 in range(1, self.size + 1):
                    if manhattan(pos, (r2, c2)) <= 1:
                        self.tell_fact(
                            self.file_sym(r2, c2), is_true=False,
                            justification=f"Cell ({r2}, {c2}) cannot contain file: WEAK signal at ({r}, {c}) requires Manhattan distance 2."
                        )

        elif signal == "NONE":
            # File is not within Manhattan distance <= 2
            eliminated = {
                (r2, c2)
                for r2 in range(1, self.size + 1)
                for c2 in range(1, self.size + 1)
                if manhattan(pos, (r2, c2)) <= 2
            }
            self.possible_file_locations.difference_update(eliminated)
            for er, ec in eliminated:
                self.tell_fact(
                    self.file_sym(er, ec), is_true=False,
                    justification=f"Cell ({er}, {ec}) cannot contain file: NONE signal at ({r}, {c}) eliminates distance <= 2."
                )

        # Execute Forward Inference via Unit Propagation
        self.forward_infer()

    def forward_infer(self) -> bool:
        """Forward Chaining via iterative Unit Propagation.
        
        Simplifies clauses using known unit facts. If a clause with n literals
        has n-1 falsified literals, the remaining literal must be true.
        Discovers new mines and safe cells deterministically.
        
        Returns:
            True if KB remains consistent, False if a contradiction is encountered.
        """
        changed = True
        while changed:
            changed = False
            unit_literals: Set[Literal] = set()

            for clause in self.clauses:
                if len(clause) == 1:
                    unit_literals.add(next(iter(clause)))
                elif len(clause) == 0:
                    return False  # Contradiction: empty clause

            for unit in unit_literals:
                sym = unit.name
                val = unit.positive

                # Update proven state caches and proof traces
                if sym.startswith("M_"):
                    _, r_str, c_str = sym.split("_")
                    cell = (int(r_str), int(c_str))
                    lit_key = repr(unit)

                    if not val:
                        if cell not in self.proven_safe:
                            self.proven_safe.add(cell)
                            changed = True
                            if lit_key not in self.proof_traces:
                                self.proof_traces[lit_key] = (
                                    f"Cell {cell} is SAFE: Derived via forward unit propagation."
                                )
                    else:
                        if cell not in self.proven_mines:
                            self.proven_mines.add(cell)
                            changed = True
                            if lit_key not in self.proof_traces:
                                self.proof_traces[lit_key] = (
                                    f"Cell {cell} is a MINE: Derived via forward tremor disambiguation."
                                )

                neg_unit = unit.negate()
                new_clauses: Set[Clause] = set()
                for c in self.clauses:
                    if unit in c:
                        # Clause is satisfied, drop it
                        continue
                    elif neg_unit in c:
                        # Literal is falsified, remove it from clause
                        simplified = frozenset(lit for lit in c if lit != neg_unit)
                        new_clauses.add(simplified)
                        changed = True
                    else:
                        new_clauses.add(c)

                # Retain the unit fact itself
                new_clauses.add(frozenset([unit]))
                self.clauses = new_clauses

        return True

    # ---- Reverse Inference (DPLL Refutation) --------------------------
    def ask(self, query: Literal) -> Optional[bool]:
        """Reverse Inference: Evaluates whether KB |= query using DPLL refutation.
        
        To test KB |= query:
            Check if (KB AND ~query) is UNSAT. If so, query is proven True.
        To test KB |= ~query:
            Check if (KB AND query) is UNSAT. If so, query is proven False.
        Otherwise:
            Query is contingent / unknown.

        Returns:
            True if KB |= query
            False if KB |= ~query
            None if unproven / contingent
        """
        # Fast path check from confirmed caches
        if query.name.startswith("M_"):
            _, r_str, c_str = query.name.split("_")
            cell = (int(r_str), int(c_str))
            if cell in self.proven_safe:
                return not query.positive
            if cell in self.proven_mines:
                return query.positive

        # 1. Test KB |= query by checking satisfiability of (KB U {~query})
        neg_query = query.negate()
        clauses_test_true = list(self.clauses) + [frozenset([neg_query])]
        symbols_true = set(self.symbols) | {query.name}

        if not self._dpll(clauses_test_true, symbols_true, {}):
            lit_key = repr(query)
            if lit_key not in self.proof_traces:
                self.proof_traces[lit_key] = (
                    f"{query} is proven TRUE by DPLL refutation: "
                    f"Assuming {neg_query} produces a contradiction with the knowledge base."
                )
            return True

        # 2. Test KB |= ~query by checking satisfiability of (KB U {query})
        clauses_test_false = list(self.clauses) + [frozenset([query])]
        symbols_false = set(self.symbols) | {query.name}

        if not self._dpll(clauses_test_false, symbols_false, {}):
            lit_key = repr(neg_query)
            if lit_key not in self.proof_traces:
                self.proof_traces[lit_key] = (
                    f"{neg_query} is proven TRUE by DPLL refutation: "
                    f"Assuming {query} produces a contradiction with the knowledge base."
                )
            return False

        return None

    def ask_safe(self, r: int, c: int) -> bool:
        """Reverse inference query: Is cell (r, c) provably SAFE?"""
        if (r, c) in self.proven_safe:
            return True
        # Cell is safe if ~M(r,c) is entailed by KB
        query = Literal(self.mine_sym(r, c), positive=False)
        res = self.ask(query)
        if res is True:
            self.proven_safe.add((r, c))
            return True
        return False

    def ask_mine(self, r: int, c: int) -> bool:
        """Reverse inference query: Does cell (r, c) provably contain a MINE?"""
        if (r, c) in self.proven_mines:
            return True
        # Cell contains a mine if M(r,c) is entailed by KB
        query = Literal(self.mine_sym(r, c), positive=True)
        res = self.ask(query)
        if res is True:
            self.proven_mines.add((r, c))
            return True
        return False

    def is_safe(self, r: int, c: int) -> bool:
        """Returns True if cell (r, c) is proven safe (via cache or reverse inference)."""
        return self.ask_safe(r, c)

    def is_mine(self, r: int, c: int) -> bool:
        """Returns True if cell (r, c) is proven to be a mine."""
        return self.ask_mine(r, c)

    # ---- DPLL Algorithm -----------------------------------------------
    def _dpll(self, clauses: List[Clause], symbols: Set[str], model: Dict[str, bool]) -> bool:
        """Recursive Davis-Putnam-Logemann-Loveland (DPLL) SAT solver.
        
        Features:
        - Early termination upon satisfaction or contradiction
        - Unit clause propagation
        - Pure literal heuristic
        - Backtracking search with splitting
        """
        # 1. Evaluate clauses against current partial model
        all_satisfied = True
        for clause in clauses:
            res = self._eval_clause(clause, model)
            if res is False:
                return False  # Clause falsified: backtrack
            if res is not True:
                all_satisfied = False

        if all_satisfied:
            return True  # All clauses satisfied: model found

        # 2. Unit clause heuristic
        for clause in clauses:
            unassigned = [lit for lit in clause if lit.name not in model]
            if len(unassigned) == 1:
                # If all other literals in clause are falsified:
                if all(model.get(lit.name) is (not lit.positive) for lit in clause if lit.name in model):
                    unit_lit = unassigned[0]
                    new_model = model.copy()
                    new_model[unit_lit.name] = unit_lit.positive
                    new_symbols = symbols - {unit_lit.name}
                    return self._dpll(clauses, new_symbols, new_model)

        # 3. Pure symbol heuristic
        counts: Dict[str, Set[bool]] = {}
        for clause in clauses:
            if self._eval_clause(clause, model) is True:
                continue
            for lit in clause:
                if lit.name not in model:
                    counts.setdefault(lit.name, set()).add(lit.positive)

        for sym, signs in counts.items():
            if len(signs) == 1:
                new_model = model.copy()
                new_model[sym] = next(iter(signs))
                new_symbols = symbols - {sym}
                return self._dpll(clauses, new_symbols, new_model)

        # 4. Splitting step (Backtracking search)
        unassigned_symbols = [s for s in symbols if s not in model]
        if not unassigned_symbols:
            return True

        p = unassigned_symbols[0]
        rest = symbols - {p}

        # Try True branch first
        model_true = model.copy()
        model_true[p] = True
        if self._dpll(clauses, rest, model_true):
            return True

        # Try False branch
        model_false = model.copy()
        model_false[p] = False
        return self._dpll(clauses, rest, model_false)

    @staticmethod
    def _eval_clause(clause: Clause, model: Dict[str, bool]) -> Optional[bool]:
        """Evaluates a clause under a partial assignment.
        
        Returns:
            True if at least one literal is satisfied
            False if all literals are falsified
            None if undetermined (contains unassigned literals and none is True)
        """
        has_unassigned = False
        for lit in clause:
            if lit.name in model:
                if model[lit.name] == lit.positive:
                    return True
            else:
                has_unassigned = True
        return None if has_unassigned else False

    # ---- Proof Trace Retrieval ---------------------------------------
    def get_proof(self, cell_or_sym: Any, is_safe: bool = True) -> str:
        """Retrieves the human-readable proof trace for a cell or literal."""
        if isinstance(cell_or_sym, tuple):
            r, c = cell_or_sym
            sym = self.mine_sym(r, c)
            lit_key = repr(Literal(sym, not is_safe))
        elif isinstance(cell_or_sym, str):
            lit_key = cell_or_sym
        else:
            lit_key = repr(cell_or_sym)

        return self.proof_traces.get(
            lit_key,
            f"Fact {lit_key} is established in KB without explicit detailed proof record."
        )

    # ---- Public State Inspection Helpers -----------------------------
    def get_visited_cells(self) -> Set[Tuple[int, int]]:
        return set(self.visited_cells)

    def get_proven_safe_cells(self) -> Set[Tuple[int, int]]:
        return set(self.proven_safe)

    def get_proven_mine_cells(self) -> Set[Tuple[int, int]]:
        return set(self.proven_mines)

    def get_possible_file_locations(self) -> Set[Tuple[int, int]]:
        return set(self.possible_file_locations)

    def get_sensor_observations(self) -> Dict[Tuple[int, int], Dict[str, Any]]:
        return dict(self.sensor_observations)

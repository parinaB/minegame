"""Level 2: First-Order Logic (FOL) Engine for Operation Dead Drop.

Implements from scratch:
1. Terms: Variables (prefixed with '?') and Constants.
2. Predicates: First-order relations (Mine, Safe, Tremor, Adjacent, Signal, etc.).
3. Unification Algorithm:
   - Complete syntactic unification with occurs-check.
   - Variable substitution generator.
4. Forward Chaining:
   - FOL-FC-Ask using Generalized Modus Ponens.
   - Standardizing variables apart.
   - Duplicate prevention and cycle avoidance.
5. Backward Chaining:
   - FOL-BC-Ask with goal-directed search.
   - Generator of substitutions and complete proof trees.
   - Goal-stack cycle detection to handle recursive rules safely.
6. Proof Integration:
   - Hierarchical ProofStep records rules, premises, and substitutions.
   - Integration with core.proof.ProofEngine.
7. Phase 1 Knowledge Conversion:
   - Transforms PropositionalKB state into FOL atomic facts.
"""

from typing import Any, Dict, Generator, List, Optional, Set, Tuple, Union
from sim import SIZE, neighbours, manhattan


# ======================================================================
# 1. Terms & First-Order Representations
# ======================================================================

class Variable:
    """A First-Order Logic variable (conventionally prefixed with '?')."""
    __slots__ = ("name",)

    def __init__(self, name: str):
        self.name = name if name.startswith("?") else f"?{name}"

    def __eq__(self, other) -> bool:
        if isinstance(other, Variable):
            return self.name == other.name
        if isinstance(other, str):
            return self.name == (other if other.startswith("?") else f"?{other}")
        return False

    def __hash__(self) -> int:
        return hash(self.name)

    def __repr__(self) -> str:
        return self.name


class Constant:
    """A First-Order Logic constant ground term (e.g., coordinates, sensor labels)."""
    __slots__ = ("value",)

    def __init__(self, value: Any):
        # Unwrap nested Constant if passed
        self.value = value.value if isinstance(value, Constant) else value

    def __eq__(self, other) -> bool:
        if isinstance(other, Constant):
            return self.value == other.value
        return self.value == other

    def __hash__(self) -> int:
        return hash(self.value)

    def __repr__(self) -> str:
        return f"{self.value}"


Term = Union[Variable, Constant, Any]


class Predicate:
    """A First-Order Logic atom/predicate: Name(arg1, arg2, ...).
    
    Examples:
        Safe((1, 2))
        Mine(?x)
        Adjacent((1, 1), (1, 2))
        Signal((3, 3), "STRONG")
    """
    __slots__ = ("name", "args")

    def __init__(self, name: str, *args: Term):
        self.name = name
        processed_args = []
        for arg in args:
            if isinstance(arg, (Variable, Constant)):
                processed_args.append(arg)
            elif isinstance(arg, str) and arg.startswith("?"):
                processed_args.append(Variable(arg))
            elif isinstance(arg, Predicate):
                # Nested functional term or expression
                processed_args.append(arg)
            else:
                processed_args.append(Constant(arg))
        self.args = tuple(processed_args)

    def __eq__(self, other) -> bool:
        return isinstance(other, Predicate) and self.name == other.name and self.args == other.args

    def __hash__(self) -> int:
        return hash((self.name, self.args))

    def __repr__(self) -> str:
        args_str = ", ".join(repr(a) for a in self.args)
        return f"{self.name}({args_str})"


class Rule:
    """A First-Order Definite Clause: premise_1 & premise_2 & ... => conclusion."""
    __slots__ = ("premises", "conclusion", "name")

    def __init__(self, premises: List[Predicate], conclusion: Predicate, name: str = ""):
        self.premises = tuple(premises)
        self.conclusion = conclusion
        self.name = name or "DefiniteClause"

    def __repr__(self) -> str:
        premise_str = " & ".join(repr(p) for p in self.premises)
        return f"{self.name}: {premise_str} => {repr(self.conclusion)}"


# ======================================================================
# 2. Unification Algorithm with Occurs-Check
# ======================================================================

def is_variable(x: Any) -> bool:
    """Checks whether an object represents an FOL variable."""
    return isinstance(x, Variable) or (isinstance(x, str) and x.startswith("?"))


def occurs_check(var: Any, x: Any, theta: Dict[Any, Any]) -> bool:
    """Checks if variable 'var' occurs anywhere inside expression 'x' under theta.
    Prevents circular / infinite substitutions such as ?x = f(?x).
    """
    var_obj = var if isinstance(var, Variable) else Variable(var)
    if var_obj == x:
        return True
    elif is_variable(x) and x in theta:
        return occurs_check(var_obj, theta[x], theta)
    elif isinstance(x, Predicate):
        return any(occurs_check(var_obj, arg, theta) for arg in x.args)
    elif isinstance(x, (list, tuple)):
        return any(occurs_check(var_obj, item, theta) for item in x)
    return False


def unify_var(var: Any, x: Any, theta: Dict[Any, Any]) -> Optional[Dict[Any, Any]]:
    """Unifies a variable with an expression x under existing substitution theta."""
    var_obj = var if isinstance(var, Variable) else Variable(var)
    if var_obj in theta:
        return unify(theta[var_obj], x, theta)
    elif is_variable(x) and x in theta:
        return unify(var_obj, theta[x], theta)
    elif occurs_check(var_obj, x, theta):
        return None  # Occurs-check failed
    else:
        new_theta = theta.copy()
        new_theta[var_obj] = x
        return new_theta


def unify(x: Any, y: Any, theta: Optional[Dict[Any, Any]] = None) -> Optional[Dict[Any, Any]]:
    """Finds a Most General Unifier (MGU) theta for expressions x and y.
    
    Returns:
        A dictionary mapping Variables to terms, or None if unification fails.
    """
    if theta is None:
        theta = {}

    if x == y:
        return theta
    elif is_variable(x):
        return unify_var(x, y, theta)
    elif is_variable(y):
        return unify_var(y, x, theta)
    elif isinstance(x, Predicate) and isinstance(y, Predicate):
        if x.name != y.name or len(x.args) != len(y.args):
            return None
        cur_theta = theta
        for a1, a2 in zip(x.args, y.args):
            cur_theta = unify(a1, a2, cur_theta)
            if cur_theta is None:
                return None
        return cur_theta
    elif isinstance(x, (tuple, list)) and isinstance(y, (tuple, list)):
        if len(x) != len(y):
            return None
        cur_theta = theta
        for a1, a2 in zip(x, y):
            cur_theta = unify(a1, a2, cur_theta)
            if cur_theta is None:
                return None
        return cur_theta
    elif isinstance(x, Constant) or isinstance(y, Constant):
        v1 = x.value if isinstance(x, Constant) else x
        v2 = y.value if isinstance(y, Constant) else y
        return theta if v1 == v2 else None
    return None


def subst(theta: Dict[Any, Any], expr: Any) -> Any:
    """Applies substitution mapping theta to an FOL expression or term."""
    if not theta:
        return expr
    if is_variable(expr):
        var_obj = expr if isinstance(expr, Variable) else Variable(expr)
        if var_obj in theta:
            return subst(theta, theta[var_obj])
        return expr
    elif isinstance(expr, Constant):
        return expr
    elif isinstance(expr, Predicate):
        new_args = [subst(theta, arg) for arg in expr.args]
        return Predicate(expr.name, *new_args)
    elif isinstance(expr, (list, tuple)):
        return tuple(subst(theta, item) for item in expr)
    return expr


# Counter for standardizing variables apart
_var_counter = 0


def fresh_var_id() -> int:
    global _var_counter
    _var_counter += 1
    return _var_counter


def standardize_apart(rule: Rule, uid: Optional[int] = None) -> Rule:
    """Renames all variables in a rule to ensure unique variable scopes."""
    idx = uid if uid is not None else fresh_var_id()
    var_map: Dict[Variable, Variable] = {}

    def collect_vars(expr: Any):
        if is_variable(expr):
            var_obj = expr if isinstance(expr, Variable) else Variable(expr)
            if var_obj not in var_map:
                base = var_obj.name.split("_")[0]
                var_map[var_obj] = Variable(f"{base}_{idx}")
        elif isinstance(expr, Predicate):
            for a in expr.args:
                collect_vars(a)

    for p in rule.premises:
        collect_vars(p)
    collect_vars(rule.conclusion)

    new_premises = [subst(var_map, p) for p in rule.premises]
    new_conclusion = subst(var_map, rule.conclusion)
    return Rule(new_premises, new_conclusion, name=rule.name)


# ======================================================================
# 3. Proof Trees & Traces
# ======================================================================

class ProofStep:
    """Structured record of a single deductive reasoning step."""
    __slots__ = ("fact", "rule_name", "subgoals", "substitution")

    def __init__(
        self,
        fact: Predicate,
        rule_name: str = "Axiom",
        subgoals: Optional[List[Any]] = None,
        substitution: Optional[Dict] = None,
    ):
        self.fact = fact
        self.rule_name = rule_name
        self.subgoals = subgoals or []
        self.substitution = substitution or {}

    def format_proof(self, indent: int = 0) -> str:
        prefix = "  " * indent
        theta_str = (
            ", ".join(f"{k} -> {v}" for k, v in self.substitution.items())
            if self.substitution
            else "None"
        )
        line = f"{prefix}[PROOF] Fact: {self.fact} | Rule: '{self.rule_name}' | Substitution: {{{theta_str}}}"
        lines = [line]
        for sub in self.subgoals:
            if isinstance(sub, ProofStep):
                lines.append(sub.format_proof(indent + 1))
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.format_proof()


def is_variant(g1: Any, g2: Any) -> bool:
    """Checks if expressions g1 and g2 are variants (identical up to variable renaming)."""
    if not (isinstance(g1, Predicate) and isinstance(g2, Predicate)):
        return g1 == g2
    if g1.name != g2.name or len(g1.args) != len(g2.args):
        return False
    t1 = unify(g1, g2)
    t2 = unify(g2, g1)
    if t1 is None or t2 is None:
        return False
    return all(is_variable(v) for v in t1.values()) and all(is_variable(v) for v in t2.values())


# ======================================================================
# 4. First-Order Logic Knowledge Base
# ======================================================================

class FOLKnowledgeBase:
    """First-Order Logic Knowledge Base supporting Forward and Backward Chaining."""

    def __init__(self, size: int = SIZE):
        self.size = size
        self.facts: Set[Predicate] = set()
        self.rules: List[Rule] = []
        self.proofs: Dict[Predicate, ProofStep] = {}

        self._init_domain_rules()
        self._init_grid_topology()

    def _init_grid_topology(self):
        """Initializes static battlefield topology (Adjacent relation) and base clearance."""
        for r in range(1, self.size + 1):
            for c in range(1, self.size + 1):
                cell = (r, c)
                for n in neighbours(cell):
                    fact = Predicate("Adjacent", cell, n)
                    self.facts.add(fact)
                    self.proofs[fact] = ProofStep(fact, rule_name="GridTopology")

        # Base clearance: (1, 1), (1, 2), (2, 1) are guaranteed safe
        for base_cell in [(1, 1), (1, 2), (2, 1)]:
            fact = Predicate("Safe", base_cell)
            self.facts.add(fact)
            self.proofs[fact] = ProofStep(fact, rule_name="MissionBaseClearance")

    def _init_domain_rules(self):
        """Initializes canonical First-Order Logic definite clauses for the minefield."""
        x = Variable("?x")
        y = Variable("?y")
        z = Variable("?z")

        # Rule 1: NoTremor safety propagation
        # Adjacent(?x, ?y) & NoTremor(?x) => Safe(?y)
        self.add_rule(
            Rule(
                [Predicate("Adjacent", x, y), Predicate("NoTremor", x)],
                Predicate("Safe", y),
                name="NoTremorSafetyRule",
            )
        )

        # Rule 2: Strong Signal File Proximity
        # StrongSignal(?x) & Adjacent(?x, ?y) => FileCandidate(?y)
        self.add_rule(
            Rule(
                [Predicate("StrongSignal", x), Predicate("Adjacent", x, y)],
                Predicate("FileCandidate", y),
                name="StrongSignalProximityRule",
            )
        )

        # Rule 3: Safe Path Connectivity (Transitive / Recursive)
        # Safe(?x) & Adjacent(?x, ?y) & Safe(?y) => SafeStep(?x, ?y)
        self.add_rule(
            Rule(
                [Predicate("Safe", x), Predicate("Adjacent", x, y), Predicate("Safe", y)],
                Predicate("SafeStep", x, y),
                name="SafeStepRule",
            )
        )

    def add_rule(self, rule: Rule):
        """Registers a First-Order Definite Rule."""
        self.rules.append(rule)

    def tell(self, fact: Predicate, proof_step: Optional[ProofStep] = None):
        """Adds an atomic ground fact and applies forward inference."""
        if fact in self.facts:
            return
        self.facts.add(fact)
        if proof_step is None:
            proof_step = ProofStep(fact, rule_name="AssertedFact")
        self.proofs[fact] = proof_step

    # ------------------------------------------------------------------
    # Forward Chaining (FOL-FC-Ask)
    # ------------------------------------------------------------------
    def forward_chain(self) -> int:
        """Runs Generalized Modus Ponens forward chaining to fixpoint.
        
        Returns:
            Number of newly derived facts.
        """
        new_facts_count = 0
        added = True

        while added:
            added = False
            for rule in self.rules:
                std_rule = standardize_apart(rule)
                matches = self._match_premises(list(std_rule.premises), {}, [])
                for theta, sub_proofs in matches:
                    new_fact = subst(theta, std_rule.conclusion)
                    # Ground facts only; prevent duplicates
                    if new_fact not in self.facts:
                        self.facts.add(new_fact)
                        step = ProofStep(
                            fact=new_fact,
                            rule_name=rule.name,
                            subgoals=sub_proofs,
                            substitution=theta,
                        )
                        self.proofs[new_fact] = step
                        added = True
                        new_facts_count += 1

        return new_facts_count

    def fol_fc_ask(self, query: Optional[Predicate] = None) -> List[Tuple[Dict, ProofStep]]:
        """Applies forward chaining and returns answers matching query."""
        self.forward_chain()
        results = []
        if query is not None:
            for fact in self.facts:
                theta = unify(query, fact)
                if theta is not None:
                    proof = self.proofs.get(fact, ProofStep(fact, rule_name="KnownFact"))
                    results.append((theta, proof))
        return results

    def _match_premises(
        self, premises: List[Predicate], theta: Dict, proof_accum: List[ProofStep]
    ) -> List[Tuple[Dict, List[ProofStep]]]:
        """Recursively matches rule premises against known facts."""
        if not premises:
            return [(theta, proof_accum)]

        first = subst(theta, premises[0])
        rest = premises[1:]
        results = []

        for fact in self.facts:
            if fact.name == first.name:
                unify_res = unify(first, fact, theta)
                if unify_res is not None:
                    step = self.proofs.get(fact, ProofStep(fact, rule_name="KnownFact"))
                    results.extend(
                        self._match_premises(rest, unify_res, proof_accum + [step])
                    )
        return results

    # ------------------------------------------------------------------
    # Backward Chaining (FOL-BC-Ask)
    # ------------------------------------------------------------------
    def fol_bc_ask(self, query: Predicate) -> List[Tuple[Dict, ProofStep]]:
        """Applies goal-directed backward chaining (FOL-BC-Ask) starting from query.
        
        Returns:
            List of (substitution_dict, ProofStep) tuples for each proof.
        """
        results = []
        for theta, proof in self._fol_bc_or(query, {}, goal_stack=[]):
            results.append((theta, proof))
        return results

    def ask(self, query: Predicate) -> Tuple[bool, Optional[ProofStep]]:
        """Convenience query method returning (is_proved, proof_step)."""
        answers = self.fol_bc_ask(query)
        if answers:
            return True, answers[0][1]
        return False, None

    def _fol_bc_or(
        self, goal: Predicate, theta: Dict, goal_stack: List[Predicate]
    ) -> Generator[Tuple[Dict, ProofStep], None, None]:
        """Goal-directed disjunctive search for backward chaining."""
        # 1. Check direct unification with known facts
        for fact in self.facts:
            if fact.name == goal.name:
                sub_theta = unify(goal, fact, theta)
                if sub_theta is not None:
                    proven_fact = subst(sub_theta, goal)
                    fact_proof = self.proofs.get(fact, ProofStep(fact, rule_name="DirectFact"))
                    yield sub_theta, fact_proof

        # 2. Cycle detection and depth limiting to avoid infinite loops on recursive rules
        if len(goal_stack) >= 6:
            return

        current_canonical = subst(theta, goal)
        if any(is_variant(g, current_canonical) for g in goal_stack):
            return

        new_stack = goal_stack + [current_canonical]

        # 3. Match against rule conclusions
        for rule in self.rules:
            std_rule = standardize_apart(rule, fresh_var_id())
            sub_theta = unify(goal, std_rule.conclusion, theta)
            if sub_theta is not None:
                for theta_prime, subproofs in self._fol_bc_and(
                    list(std_rule.premises), sub_theta, new_stack
                ):
                    proven_fact = subst(theta_prime, goal)
                    proof = ProofStep(
                        fact=proven_fact,
                        rule_name=rule.name,
                        subgoals=subproofs,
                        substitution=theta_prime,
                    )
                    yield theta_prime, proof

    def _fol_bc_and(
        self, goals: List[Predicate], theta: Optional[Dict], goal_stack: List[Predicate]
    ) -> Generator[Tuple[Dict, List[ProofStep]], None, None]:
        """Conjunctive search verifying all premises of a rule."""
        if theta is None:
            return
        if not goals:
            yield theta, []
            return

        first, rest = goals[0], goals[1:]
        first_subst = subst(theta, first)

        for theta_prime, first_proof in self._fol_bc_or(first_subst, theta, goal_stack):
            for theta_double_prime, rest_proofs in self._fol_bc_and(
                rest, theta_prime, goal_stack
            ):
                yield theta_double_prime, [first_proof] + rest_proofs

    # ------------------------------------------------------------------
    # Phase 1 Knowledge Conversion
    # ------------------------------------------------------------------
    def load_from_propositional_kb(self, prop_kb: Any):
        """Converts established knowledge from PropositionalKB into FOL facts."""
        # 1. Proven safe cells
        for cell in prop_kb.proven_safe:
            fact = Predicate("Safe", cell)
            self.tell(fact, ProofStep(fact, rule_name="PropositionalKB_ProvenSafe"))

        # 2. Proven mine cells
        for cell in prop_kb.proven_mines:
            fact = Predicate("Mine", cell)
            self.tell(fact, ProofStep(fact, rule_name="PropositionalKB_ProvenMine"))

        # 3. Visited cells
        for cell in prop_kb.visited_cells:
            fact = Predicate("Visited", cell)
            self.tell(fact, ProofStep(fact, rule_name="PropositionalKB_Visited"))

        # 4. Sensor observations
        for pos, obs in prop_kb.sensor_observations.items():
            if not obs.get("tremor", False):
                self.tell(Predicate("NoTremor", pos), ProofStep(Predicate("NoTremor", pos), rule_name="Sensor_NoTremor"))
            else:
                self.tell(Predicate("Tremor", pos), ProofStep(Predicate("Tremor", pos), rule_name="Sensor_Tremor"))

            sig = obs.get("signal", "NONE")
            self.tell(Predicate("Signal", pos, sig), ProofStep(Predicate("Signal", pos, sig), rule_name="Sensor_Signal"))
            if sig == "STRONG":
                self.tell(Predicate("StrongSignal", pos), ProofStep(Predicate("StrongSignal", pos), rule_name="Sensor_StrongSignal"))
            elif sig == "WEAK":
                self.tell(Predicate("WeakSignal", pos), ProofStep(Predicate("WeakSignal", pos), rule_name="Sensor_WeakSignal"))

        # 5. Candidate file locations
        for cell in prop_kb.possible_file_locations:
            fact = Predicate("FileCandidate", cell)
            self.tell(fact, ProofStep(fact, rule_name="PropositionalKB_FileCandidate"))

        # Trigger forward chaining on newly imported facts
        self.forward_chain()

inductive Expr : Type where
| Const : Nat → Expr
| Plus  : Expr → Expr → Expr
| Times : Expr → Expr → Expr

def eval : Expr → Nat
| .Const n => n
| .Plus  e1 e2 => eval e1 + eval e2
| .Times e1 e2 => eval e1 * eval e2

inductive Instr : Type where
| Push : Nat → Instr
| Add  : Instr
| Mult : Instr

def instr_semantics : Instr → (List Nat → List Nat)
| .Push n, s => n :: s
| .Add,  y :: x :: s => (x + y) :: s
| .Mult, y :: x :: s => (x * y) :: s
| _, _ => []

def execute : List Instr → List Nat → List Nat
| [],        s => s
| (i :: is), s => execute is (instr_semantics i s)

def compile : Expr → List Instr
| .Const x => [ .Push x ]
| .Plus  e1 e2 => compile e1 ++ compile e2 ++ [ .Add  ]
| .Times e1 e2 => compile e1 ++ compile e2 ++ [ .Mult ]

theorem execute_append
  : (execute (is₁ ++ is₂) stk) = (execute is₂ (execute is₁ stk)) := by
  induction is₁ generalizing is₂ stk with
  | nil =>
    simp [execute]
  | cons i is ih =>
    simp [execute]
    rw [ih]

theorem compile_correct : execute (compile e) stk = [ eval e ] ++ stk := by
  induction e generalizing stk with
  | Const n =>
    simp [execute, compile, eval, instr_semantics]
  | Plus x y ix iy
  | Times x y ix iy =>
    simp [compile, eval, execute_append, ix, iy, execute, instr_semantics]

theorem goal : execute (compile e) [] = [ eval e ] ++ [] :=
  compile_correct

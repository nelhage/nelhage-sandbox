inductive Form : Type where
  | 𝕡   : Form                -- propositional atom
  | dia : Form → Form         -- "later" modality
  | imp : Form → Form → Form  -- implication connective

open Form

prefix:40 "◇ " => Form.dia
infixr:25 " ⇒ " => Form.imp

-- Variables for formulas
variable {A B C : Form}

-- Proof system for our toy modal logic
inductive Proof : Form → Type where
  -- Implication axioms
  -- (named after `S` and `K` combinators)
  | axs {A B C : Form} : Proof ((A ⇒ B ⇒ C) ⇒ (A ⇒ B) ⇒ (A ⇒ C))
  | axk {A B : Form} : Proof (A ⇒ B ⇒ A)

  -- Rule of Modus Ponens
  -- if we proof `A implies B` and `A`,
  -- then we have a proof of `B`
  | mp {A B : Form} : Proof (A ⇒ B) → Proof A → Proof B

  -- Rule of Monotonocity
  -- if we prove `A implies B` and `later A`,
  -- then we have a proof of `later B`
  | mon {A B : Form} : Proof (A ⇒ B) → Proof (◇ A) → Proof (◇ B)

  -- Later axiom
  -- i.e. `later later A` implies `later A`
  | axl {A : Form} : Proof (◇ ◇ A ⇒ ◇ A)

open Proof

-- Example proof 1 : implications compose (like functions)
def proof_eg1 : Proof ((B ⇒ C) ⇒ (A ⇒ B) ⇒ (A ⇒ C)) :=
  mp (mp axs (mp axk axs)) axk

-- Example proof 2 : if `B implies C` and `A implies B`, then `A implies C`
def proof_eg2 (p : Proof (B ⇒ C)) (q : Proof (A ⇒ B)) : Proof (A ⇒ C) :=
  mp (mp proof_eg1 p) q

-- Example proof 3 : if `A implies later B` and `later A`, then `later B`
def proof_eg3 (p : Proof (A ⇒ ◇ B)) (q : Proof (◇ A)) : Proof (◇ B) :=
  mp axl (mon p q)

-- Predicate on booleans that holds when the boolean value is true
inductive IsTrue : Bool → Prop where
  | yes : IsTrue true

-- Models assigning meaning to logical formulae
structure Model : Type 1 where
  -- Timestamps
  𝕋 : Type
  -- Ordering of timestamps
  lt : 𝕋 → 𝕋 → Prop
  -- Ordering is transitive
  lt_trans : ∀ {n₁ n₂ n₃ : 𝕋}, lt n₁ n₂ → lt n₂ n₃ → lt n₁ n₃
  -- Configurable truth of 𝕡 at each timestamp
  truth_p : 𝕋 → Bool

-- Given a model, we can interpret formulae w.r.t. time

-- Time-specific truth of formulae
-- `n ⊩ [ℳ] A` means `A` is true at timestamp `n`
def sat (ℳ : Model) (n : ℳ.𝕋) : Form → Prop
  | 𝕡     => IsTrue (ℳ.truth_p n)
  | a ⇒ b => sat ℳ n a → sat ℳ n b
  | ◇ a   => ∃ m, ℳ.lt n m ∧ sat ℳ m a

notation:20 n:21 " ⊩[" ℳ "] " A:21 => sat ℳ n A

-- Validity of formulae i.e. formulae that are always true

def valid (ℳ : Model) (A : Form) : Prop := ∀ n, n ⊩[ℳ] A

notation:20 "⋆⊩[" ℳ "] " A:21 => valid ℳ A

-- Soundness of proofs : If `A` is provable, then `A` is valid

theorem soundness (ℳ : Model) (h : Proof A) : valid ℳ A := by
  induction h with
  | axk => exact fun _ a _ => a
  | axs => exact fun _ f g a => f a (g a)
  | mp _ _ ihf iha => exact fun n => ihf n (iha n)
  | mon _ _ ihf iht =>
      intro n
      obtain ⟨m, hnm, a⟩ := iht n
      exact ⟨m, hnm, ihf m a⟩
  | axl =>
      intro n ⟨m, hnm, o, hmo, a⟩
      exact ⟨o, ℳ.lt_trans hnm hmo, a⟩

-- Let `𝕡` denote "it rains"
def itRains : Form := 𝕡

-- Let `◇` denote "later"
def later : Form → Form := Form.dia

-- Let's take 4, 5, and 6 pm as our timestamps
inductive 𝕋' : Type where
  | four_pm
  | five_pm
  | six_pm

open 𝕋'

-- Specify the expected ordering on timestamps
inductive Before : 𝕋' → 𝕋' → Prop where
  | fourbeforefive : Before four_pm five_pm
  | fourbeforesix : Before four_pm six_pm
  | fivebeforesix : Before five_pm six_pm

-- Show `Before` is transitive

theorem before_trans {n₁ n₂ n₃ : 𝕋'} (h₁ : Before n₁ n₂) (h₂ : Before n₂ n₃) :
  Before n₁ n₃ := by
  cases h₁ <;> cases h₂
  exact Before.fourbeforesix

-- Let us say it rained at 5 pm
-- but not at 4 pm or 6 pm
def rainedAt : 𝕋' → Bool
  | four_pm => false
  | five_pm => true
  | six_pm  => false

-- Build a model with above components
def ℳ' : Model where
  𝕋         := 𝕋'
  lt        := Before
  lt_trans  := before_trans
  truth_p   := rainedAt


-- Challenge

-- It is not true that, for all A, we can prove that "later A implies A"
theorem futureIsNotNow : (∀ A, Proof (◇ A ⇒ A)) → False := by
  intro a
  have prf := a 𝕡
  have sound := (soundness ℳ' prf) four_pm
  simp only [sat] at sound
  have hfive : IsTrue (ℳ'.truth_p five_pm) := by
    cbv
    exact IsTrue.yes
  have hfourfive : ℳ'.lt four_pm five_pm := by
    cbv
    exact Before.fourbeforefive
  have hfour := sound ⟨five_pm, hfourfive, hfive⟩
  cbv at hfour
  cases hfour

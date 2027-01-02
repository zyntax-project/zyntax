//! # Typed Control Flow Graph Builder
//!
//! This module creates CFG structures from TypedAST without converting to HIR first.
//! This breaks the circular dependency between CFG and SSA construction:
//! - TypedCfgBuilder creates CFG structure from TypedAST (control flow only)
//! - SsaBuilder then processes TypedStatements to emit HIR instructions
//!
//! This is the solution to Gap #4 (CFG Construction) described in INTEGRATION_GAPS_ANALYSIS.md

use crate::CompilerResult;
use crate::hir::HirId;
use petgraph::graph::{DiGraph, NodeIndex};
use std::borrow::Cow;
use std::collections::HashMap;
use zyntax_typed_ast::{
    InternedString, Span, Type,
    typed_ast::{TypedBlock, TypedExpression, TypedNode, TypedPattern, TypedStatement, typed_node},
};

/// A `with H { body }` scope discovered during CFG construction.
/// Consumed by `LoweringContext` after SSA to emit
/// `__zyntax_effect_push_handler` at `entry` and
/// `__zyntax_effect_pop_handler` on every edge that leaves the scope.
#[derive(Debug, Clone)]
pub struct WithScopeInfo {
    /// The handler name (`with H`) — resolved to a `HirEffectHandler`
    /// at the post-SSA lowering pass.
    pub handler_name: InternedString,
    /// Block where the scope begins (push the handler here). This is
    /// also the entry of the body's block subgraph.
    pub entry: HirId,
    /// Every block outside the scope that control can go to from it:
    /// what follows it, and the targets of its jumps. The scope is what
    /// `entry` reaches without passing one, which takes in the blocks
    /// made for the expressions of its statements.
    pub exits: Vec<HirId>,
}

/// Builder for creating CFG from TypedAST
pub struct TypedCfgBuilder {
    /// Next block ID to allocate
    next_block_id: u32,
    /// Stack of loop contexts for Break/Continue handling
    /// Each entry is (header_id, after_id) for the loop
    loop_stack: Vec<(HirId, HirId)>,
    /// The block each label of the function starts, made when the
    /// label or a `goto` to it is first met.
    labels: HashMap<InternedString, HirId>,
    /// `with` scopes discovered during construction, in source order.
    pub with_scopes: Vec<WithScopeInfo>,
    /// Distinguishes this builder's hidden locals from those of every
    /// other builder run over the same function.
    name_scope: String,
    /// The innermost loop around each block made, as (continue target,
    /// exit). A block outside every loop has no entry.
    pub loop_of: HashMap<HirId, (HirId, HirId)>,
}

/// A statement of a block: the body's own, borrowed, or one the
/// builder made.
pub type CfgStmt<'a> = Cow<'a, TypedNode<TypedStatement>>;
/// An expression a terminator tests or returns, borrowed or made.
pub type CfgExpr<'a> = Cow<'a, TypedNode<TypedExpression>>;

/// Control flow graph with TypedAST statements (not yet converted to HIR)
pub struct TypedControlFlowGraph<'a> {
    /// Graph structure: nodes are basic blocks, edges are control flow
    pub graph: DiGraph<TypedBasicBlock<'a>, ()>,
    /// Entry block node
    pub entry: NodeIndex,
    /// Exit block node
    pub exit: NodeIndex,
    /// Map from HirId to graph node
    pub block_map: HashMap<HirId, NodeIndex>,
    /// Map from graph node to HirId
    pub node_map: HashMap<NodeIndex, HirId>,
    /// The innermost loop around each block, as (continue target, exit).
    pub loop_of: HashMap<HirId, (HirId, HirId)>,
}

/// A basic block containing TypedAST statements
#[derive(Debug, Clone)]
pub struct TypedBasicBlock<'a> {
    /// Unique ID for this block
    pub id: HirId,
    /// Label for this block (optional)
    pub label: Option<InternedString>,
    /// Statements in this block
    pub statements: Vec<CfgStmt<'a>>,
    /// How control flow exits this block
    pub terminator: TypedTerminator<'a>,
    /// The arms this block's jump leaves, innermost first, each as its
    /// match and its position there. What such an arm bound stops being
    /// visible there.
    pub leaves_arms: Vec<(HirId, usize)>,
}

/// What a match arm's body splits into: its own statements, or the one
/// expression statement made for a body that is not a block.
enum ArmBody<'a> {
    Statements(&'a [TypedNode<TypedStatement>]),
    Expression(TypedNode<TypedStatement>),
}

/// Control flow terminator for TypedBasicBlock
#[derive(Debug, Clone)]
pub enum TypedTerminator<'a> {
    /// Return from function
    Return(Option<CfgExpr<'a>>),
    /// Unconditional jump to block
    Jump(HirId),
    /// Conditional branch
    CondBranch {
        condition: CfgExpr<'a>,
        true_target: HirId,
        false_target: HirId,
    },
    /// Test a match's value against one arm's pattern, binding what the
    /// pattern names on the way to `true_target`
    PatternTest {
        /// The block that evaluated the value: its id names the match
        match_id: HirId,
        pattern: &'a TypedNode<TypedPattern>,
        /// The arm's body: `true_target`, unless a guard is there
        body: HirId,
        true_target: HirId,
        false_target: HirId,
    },
    /// No arm of the match took the value. The arms cover every value
    /// it can have, so control never arrives
    NoMatch(HirId),
    /// Unreachable code
    Unreachable,
}

impl TypedCfgBuilder {
    pub fn new() -> Self {
        Self {
            next_block_id: 0,
            loop_stack: Vec::new(),
            labels: HashMap::new(),
            with_scopes: Vec::new(),
            name_scope: String::new(),
            loop_of: HashMap::new(),
        }
    }

    /// A builder for statements nested in an expression of a function
    /// another builder already split. `scope` must differ between the
    /// builders run over one function, so their hidden locals do not
    /// share names. `outer` is the loop around the expression, as
    /// (continue target, exit): a `break` or `continue` among the
    /// statements that no loop of their own encloses acts on it.
    pub fn nested(scope: &str, outer: Option<(HirId, HirId)>) -> Self {
        Self {
            name_scope: format!("{scope}_"),
            loop_stack: outer.into_iter().collect(),
            ..Self::new()
        }
    }

    /// Generate a new unique block ID
    fn new_block_id(&mut self) -> HirId {
        let id = HirId::new();
        self.next_block_id += 1;
        id
    }

    /// The block a label starts, the same for every mention of it.
    fn label_block(&mut self, name: InternedString) -> HirId {
        if let Some(&id) = self.labels.get(&name) {
            return id;
        }
        let id = self.new_block_id();
        self.labels.insert(name, id);
        id
    }

    /// A local the builder introduces for itself, named so no source
    /// program can spell it and distinct per loop variable and block.
    fn hidden_name(&mut self, role: &str, loop_var: InternedString) -> InternedString {
        let n = self.next_block_id;
        self.next_block_id += 1;
        InternedString::new_global(&format!(
            "__{role}_{}_{}{n}",
            loop_var.resolve_global().unwrap_or_default(),
            self.name_scope
        ))
    }

    /// The steps of a loop over what has a length and an element at each
    /// position. The sequence is evaluated once. A list is asked for its
    /// length on each step, so one that changes in the body is never read
    /// past its end; text does not change.
    fn sequence_steps(
        &mut self,
        var_name: InternedString,
        sequence: &TypedNode<TypedExpression>,
    ) -> SequenceSteps {
        use zyntax_typed_ast::PrimitiveType;
        use zyntax_typed_ast::typed_ast::{
            BinaryOp, TypedBinary, TypedIndex, TypedLet, TypedLiteral, TypedMethodCall,
        };
        let span = sequence.span;
        let count_ty = Type::Primitive(PrimitiveType::I64);
        let is_text = matches!(sequence.ty, Type::Primitive(PrimitiveType::String));
        let element_ty = match &sequence.ty {
            Type::Array { element_type, .. } => (**element_type).clone(),
            _ if is_text => Type::Primitive(PrimitiveType::Char),
            _ => Type::Unknown,
        };
        let bind = |name: InternedString, ty: &Type, value: TypedNode<TypedExpression>| {
            typed_node(
                TypedStatement::Let(TypedLet {
                    name,
                    ty: ty.clone(),
                    mutability: zyntax_typed_ast::Mutability::Mutable,
                    initializer: Some(Box::new(value)),
                    span,
                }),
                Type::Primitive(PrimitiveType::Unit),
                span,
            )
        };
        let number = |n: i128| {
            typed_node(
                TypedExpression::Literal(TypedLiteral::Integer(n)),
                count_ty.clone(),
                span,
            )
        };
        let binary = |op: BinaryOp, left, right, ty: Type| {
            typed_node(
                TypedExpression::Binary(TypedBinary {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                }),
                ty,
                span,
            )
        };

        let (sequence_name, at_name) = (
            self.hidden_name("sequence", var_name),
            self.hidden_name("at", var_name),
        );
        let held = || {
            typed_node(
                TypedExpression::Variable(sequence_name),
                sequence.ty.clone(),
                span,
            )
        };
        let at = || typed_node(TypedExpression::Variable(at_name), count_ty.clone(), span);
        let mut length = typed_node(
            TypedExpression::MethodCall(TypedMethodCall {
                receiver: Box::new(held()),
                method: InternedString::new_global(LOOP_LENGTH),
                type_args: vec![],
                positional_args: vec![],
                named_args: vec![],
            }),
            count_ty.clone(),
            span,
        );

        let mut before = vec![
            bind(sequence_name, &sequence.ty, sequence.clone()),
            bind(at_name, &count_ty, number(0)),
        ];
        if is_text {
            let end_name = self.hidden_name("end", var_name);
            before.push(bind(end_name, &count_ty, length));
            length = typed_node(TypedExpression::Variable(end_name), count_ty.clone(), span);
        }
        let element = typed_node(
            TypedExpression::Index(TypedIndex {
                object: Box::new(held()),
                index: Box::new(at()),
                checked: false,
            }),
            element_ty.clone(),
            span,
        );
        SequenceSteps {
            before,
            more: binary(
                BinaryOp::Lt,
                at(),
                length,
                Type::Primitive(PrimitiveType::Bool),
            ),
            element: bind(var_name, &element_ty, element),
            next: binary(
                BinaryOp::Assign,
                at(),
                binary(BinaryOp::Add, at(), number(1), count_ty.clone()),
                count_ty.clone(),
            ),
        }
    }

    /// The blocks of a loop that runs `first` and then `body` while `more`
    /// holds, and `next` after each time, which a `continue` goes to.
    /// `entry` ends with `statements` and goes to it. Returns the block
    /// after the loop, which is not made yet.
    #[allow(clippy::too_many_arguments)]
    fn split_counted_loop<'a>(
        &mut self,
        all_blocks: &mut Vec<TypedBasicBlock<'a>>,
        entry: HirId,
        statements: Vec<Cow<'a, TypedNode<TypedStatement>>>,
        more: TypedNode<TypedExpression>,
        first: Option<TypedNode<TypedStatement>>,
        next: TypedNode<TypedExpression>,
        body: &'a TypedBlock,
    ) -> CompilerResult<HirId> {
        let header_id = self.new_block_id();
        let body_id = self.new_block_id();
        let update_id = self.new_block_id();
        let after_id = self.new_block_id();

        all_blocks.push(TypedBasicBlock {
            id: entry,
            label: None,
            statements,
            terminator: TypedTerminator::Jump(header_id),
            leaves_arms: Vec::new(),
        });
        all_blocks.push(TypedBasicBlock {
            id: header_id,
            label: None,
            statements: vec![],
            terminator: TypedTerminator::CondBranch {
                condition: Cow::Owned(more),
                true_target: body_id,
                false_target: after_id,
            },
            leaves_arms: Vec::new(),
        });

        let written_id = match first {
            Some(first) => {
                let written_id = self.new_block_id();
                all_blocks.push(TypedBasicBlock {
                    id: body_id,
                    label: None,
                    statements: vec![Cow::Owned(first)],
                    terminator: TypedTerminator::Jump(written_id),
                    leaves_arms: Vec::new(),
                });
                written_id
            }
            None => body_id,
        };
        self.loop_stack.push((update_id, after_id));
        let (body_blocks, _, body_exit) = self.split_at_control_flow(body, written_id, false)?;
        all_blocks.extend(body_blocks);
        self.loop_stack.pop();

        if let Some(last_block) = all_blocks.iter_mut().rev().find(|b| b.id == body_exit)
            && matches!(last_block.terminator, TypedTerminator::Unreachable)
        {
            last_block.terminator = TypedTerminator::Jump(update_id);
        }

        let span = next.span;
        all_blocks.push(TypedBasicBlock {
            id: update_id,
            label: None,
            statements: vec![Cow::Owned(typed_node(
                TypedStatement::Expression(Box::new(next)),
                Type::Primitive(zyntax_typed_ast::PrimitiveType::Unit),
                span,
            ))],
            terminator: TypedTerminator::Jump(header_id),
            leaves_arms: Vec::new(),
        });
        Ok(after_id)
    }

    /// Build CFG from a typed block
    /// entry_block_id should be the ID of the entry block from the HirFunction
    pub fn build_from_block<'a>(
        &mut self,
        block: &'a TypedBlock,
        entry_block_id: HirId,
    ) -> CompilerResult<TypedControlFlowGraph<'a>> {
        let mut graph = DiGraph::new();
        let mut block_map = HashMap::new();
        let mut node_map = HashMap::new();

        // Use the provided entry block ID (from HirFunction)
        let entry_id = entry_block_id;

        // Process block with control flow splitting (this is a function body)
        let (blocks, entry_id_final, exit_id) =
            self.split_at_control_flow(block, entry_id, true)?;

        // Add all blocks to graph and create mapping
        for typed_block in blocks {
            let block_id = typed_block.id;
            let node = graph.add_node(typed_block);
            block_map.insert(block_id, node);
            node_map.insert(node, block_id);
        }

        // Add edges based on terminators
        // Collect edges first to avoid borrow checker issues
        let edges_to_add: Vec<(NodeIndex, NodeIndex)> = graph
            .node_indices()
            .filter_map(|node| {
                let block = &graph[node];
                match &block.terminator {
                    TypedTerminator::Jump(target) => block_map
                        .get(target)
                        .map(|&target_node| vec![(node, target_node)]),
                    TypedTerminator::CondBranch {
                        true_target,
                        false_target,
                        ..
                    } => {
                        let mut edges = Vec::new();
                        if let Some(&true_node) = block_map.get(true_target) {
                            edges.push((node, true_node));
                        }
                        if let Some(&false_node) = block_map.get(false_target) {
                            edges.push((node, false_node));
                        }
                        if edges.is_empty() { None } else { Some(edges) }
                    }
                    TypedTerminator::PatternTest {
                        true_target,
                        false_target,
                        ..
                    } => Some(
                        [true_target, false_target]
                            .into_iter()
                            .filter_map(|target| Some((node, *block_map.get(target)?)))
                            .collect(),
                    ),
                    TypedTerminator::Return(_)
                    | TypedTerminator::NoMatch(_)
                    | TypedTerminator::Unreachable => None,
                }
            })
            .flatten()
            .collect();

        // A `break` or `continue` in a block value leaves from inside the
        // block that holds the expression. Its edge is made when the
        // expression is lowered, but phi placement and sealing need it
        // now.
        let mut edges_to_add = edges_to_add;
        for node in graph.node_indices() {
            let block = &graph[node];
            let Some(&(continue_target, exit)) = self.loop_of.get(&block.id) else {
                continue;
            };
            let (breaks, continues) = escaping_jumps(block);
            for (jumps, target) in [(breaks, exit), (continues, continue_target)] {
                if jumps
                    && let Some(&target_node) = block_map.get(&target)
                    && !edges_to_add.contains(&(node, target_node))
                {
                    edges_to_add.push((node, target_node));
                }
            }
        }

        // Add collected edges
        for (source, target) in edges_to_add {
            graph.add_edge(source, target, ());
        }

        let entry_node = block_map[&entry_id_final];
        let exit_node = block_map[&exit_id];

        Ok(TypedControlFlowGraph {
            graph,
            entry: entry_node,
            exit: exit_node,
            block_map,
            node_map,
            loop_of: self.loop_of.clone(),
        })
    }

    /// Process a TypedBlock into a TypedBasicBlock
    fn process_block<'a>(
        &mut self,
        block: &'a TypedBlock,
        block_id: HirId,
    ) -> CompilerResult<(TypedBasicBlock<'a>, HirId)> {
        let mut statements = Vec::new();
        let mut terminator = TypedTerminator::Unreachable;

        // Process each statement
        for stmt in &block.statements {
            match &stmt.node {
                TypedStatement::Return(expr) => {
                    // Explicit return terminates the block
                    terminator = TypedTerminator::Return(expr.as_deref().map(Cow::Borrowed));
                    break; // No more statements after return
                }

                // For all other statements, treat as non-terminating
                _ => {
                    statements.push(Cow::Borrowed(stmt));
                }
            }
        }

        Ok((
            TypedBasicBlock {
                id: block_id,
                label: None,
                statements,
                terminator,
                leaves_arms: Vec::new(),
            },
            block_id, // exit_id (same as entry for simple blocks)
        ))
    }

    /// Split a block at control flow boundaries
    /// Returns (all_blocks, entry_block_id, exit_block_id)
    ///
    /// `is_function_body`: if true, treat a single trailing expression as an implicit return
    fn split_at_control_flow<'a>(
        &mut self,
        block: &'a TypedBlock,
        entry_id: HirId,
        is_function_body: bool,
    ) -> CompilerResult<(Vec<TypedBasicBlock<'a>>, HirId, HirId)> {
        self.split_statements(&block.statements, entry_id, is_function_body)
    }

    /// [`Self::split_at_control_flow`] over a statement list.
    pub(crate) fn split_statements<'a>(
        &mut self,
        statements: &'a [TypedNode<TypedStatement>],
        entry_id: HirId,
        is_function_body: bool,
    ) -> CompilerResult<(Vec<TypedBasicBlock<'a>>, HirId, HirId)> {
        let split = self.split_statements_in_loop(statements, entry_id, is_function_body)?;
        // The loop bodies split inside recorded their own blocks first.
        if let Some(&innermost) = self.loop_stack.last() {
            for block in &split.0 {
                self.loop_of.entry(block.id).or_insert(innermost);
            }
        }
        Ok(split)
    }

    /// One statement with no control flow of its own as a block, as
    /// [`Self::split_statements`] makes it.
    fn single_statement_block<'a>(
        &mut self,
        statement: CfgStmt<'a>,
        id: HirId,
    ) -> (Vec<TypedBasicBlock<'a>>, HirId, HirId) {
        if let Some(&innermost) = self.loop_stack.last() {
            self.loop_of.entry(id).or_insert(innermost);
        }
        let block = TypedBasicBlock {
            id,
            label: None,
            statements: vec![statement],
            terminator: TypedTerminator::Unreachable,
            leaves_arms: Vec::new(),
        };
        (vec![block], id, id)
    }

    fn split_statements_in_loop<'a>(
        &mut self,
        statements: &'a [TypedNode<TypedStatement>],
        entry_id: HirId,
        is_function_body: bool,
    ) -> CompilerResult<(Vec<TypedBasicBlock<'a>>, HirId, HirId)> {
        log::debug!(
            "[CFG] split_at_control_flow: entry_id={:?}, statements={}",
            entry_id,
            statements.len()
        );
        let mut all_blocks = Vec::new();
        let mut current_statements = Vec::new();
        let mut current_block_id = entry_id;
        let mut exit_id = entry_id;

        for (stmt_idx, stmt) in statements.iter().enumerate() {
            log::debug!(
                "[CFG]   stmt[{}]: {:?}, current_block={:?}",
                stmt_idx,
                std::mem::discriminant(&stmt.node),
                current_block_id
            );
            match &stmt.node {
                TypedStatement::If(if_stmt) => {
                    // Create block for statements before If
                    let then_id = self.new_block_id();
                    let else_id = if if_stmt.else_block.is_some() {
                        self.new_block_id()
                    } else {
                        self.new_block_id() // Merge block
                    };
                    let merge_id = self.new_block_id();

                    // Current block ends with conditional branch
                    all_blocks.push(TypedBasicBlock {
                        id: current_block_id,
                        label: None,
                        statements: std::mem::take(&mut current_statements),
                        terminator: TypedTerminator::CondBranch {
                            condition: Cow::Borrowed(&*if_stmt.condition),
                            true_target: then_id,
                            false_target: else_id,
                        },
                        leaves_arms: Vec::new(),
                    });

                    // Process then block (not a function body)
                    let (then_blocks, _, then_exit) =
                        self.split_at_control_flow(&if_stmt.then_block, then_id, false)?;
                    all_blocks.extend(then_blocks);

                    // Check if then block has a definite terminator (return) BEFORE modifying
                    let then_returns = all_blocks
                        .iter()
                        .rev()
                        .find(|b| b.id == then_exit)
                        .map(|b| matches!(b.terminator, TypedTerminator::Return(_)))
                        .unwrap_or(false);

                    // Make then block jump to merge if it doesn't already have a definite terminator
                    if !then_returns {
                        if let Some(last_block) =
                            all_blocks.iter_mut().rev().find(|b| b.id == then_exit)
                        {
                            if matches!(last_block.terminator, TypedTerminator::Unreachable) {
                                last_block.terminator = TypedTerminator::Jump(merge_id);
                            }
                        }
                    }

                    // Process else block or create empty else
                    let else_returns = if let Some(ref else_block) = if_stmt.else_block {
                        let (else_blocks, _, else_exit) =
                            self.split_at_control_flow(else_block, else_id, false)?;
                        all_blocks.extend(else_blocks);

                        // Check if else block has a definite terminator (return) BEFORE modifying
                        let has_definite_terminator = all_blocks
                            .iter()
                            .rev()
                            .find(|b| b.id == else_exit)
                            .map(|b| matches!(b.terminator, TypedTerminator::Return(_)))
                            .unwrap_or(false);

                        // Make else block jump to merge if it doesn't have a definite terminator
                        if !has_definite_terminator {
                            if let Some(last_block) =
                                all_blocks.iter_mut().rev().find(|b| b.id == else_exit)
                            {
                                if matches!(last_block.terminator, TypedTerminator::Unreachable) {
                                    last_block.terminator = TypedTerminator::Jump(merge_id);
                                }
                            }
                        }

                        has_definite_terminator
                    } else {
                        // Empty else block jumps directly to merge
                        all_blocks.push(TypedBasicBlock {
                            id: else_id,
                            label: None,
                            statements: vec![],
                            terminator: TypedTerminator::Jump(merge_id),
                            leaves_arms: Vec::new(),
                        });
                        false
                    };

                    // Only create merge block if at least one branch can reach it
                    // If both branches return/break/continue, there's no merge point
                    if then_returns && else_returns {
                        // Both branches have definite terminators - no merge block needed
                        // The if statement itself terminates the function/loop
                        exit_id = current_block_id; // Exit at the if block
                        // Don't update current_block_id - we're done
                        // Early return to avoid creating unreachable merge block
                        return Ok((all_blocks, entry_id, exit_id));
                    } else {
                        // Start new block after If (merge point)
                        current_statements = Vec::new();
                        current_block_id = merge_id;
                        exit_id = merge_id;
                    }
                }

                TypedStatement::While(while_stmt) => {
                    log::debug!(
                        "[CFG] While: closing current_block={:?} with {} stmts",
                        current_block_id,
                        current_statements.len()
                    );
                    // Create blocks for while loop
                    let header_id = self.new_block_id();
                    let body_id = self.new_block_id();
                    let after_id = self.new_block_id();
                    log::debug!(
                        "[CFG] While: created header={:?}, body={:?}, after={:?}",
                        header_id,
                        body_id,
                        after_id
                    );

                    // Current block ends with jump to header
                    all_blocks.push(TypedBasicBlock {
                        id: current_block_id,
                        label: None,
                        statements: std::mem::take(&mut current_statements),
                        terminator: TypedTerminator::Jump(header_id),
                        leaves_arms: Vec::new(),
                    });

                    // Header block evaluates condition
                    all_blocks.push(TypedBasicBlock {
                        id: header_id,
                        label: None,
                        statements: vec![],
                        terminator: TypedTerminator::CondBranch {
                            condition: Cow::Borrowed(&*while_stmt.condition),
                            true_target: body_id,
                            false_target: after_id,
                        },
                        leaves_arms: Vec::new(),
                    });

                    // Push loop context for Break/Continue
                    self.loop_stack.push((header_id, after_id));

                    // Process body block
                    log::debug!("[CFG] While: processing body with entry={:?}", body_id);
                    let (body_blocks, _, body_exit) =
                        self.split_at_control_flow(&while_stmt.body, body_id, false)?;
                    log::debug!(
                        "[CFG] While: body returned {} blocks, body_exit={:?}",
                        body_blocks.len(),
                        body_exit
                    );
                    all_blocks.extend(body_blocks);

                    // Pop loop context
                    self.loop_stack.pop();

                    // Make body block jump back to header
                    if let Some(last_block) =
                        all_blocks.iter_mut().rev().find(|b| b.id == body_exit)
                    {
                        log::debug!(
                            "[CFG] While: body_exit block has terminator: {:?}",
                            last_block.terminator
                        );
                        if matches!(last_block.terminator, TypedTerminator::Unreachable) {
                            log::debug!("[CFG] While: setting body_exit to Jump(header)");
                            last_block.terminator = TypedTerminator::Jump(header_id);
                        }
                    }

                    // Continue with after block for subsequent statements
                    current_statements = Vec::new();
                    current_block_id = after_id;
                    exit_id = after_id;
                    log::debug!(
                        "[CFG] While: continuing with current_block={:?}",
                        current_block_id
                    );
                }

                TypedStatement::Loop(loop_stmt) => {
                    // Infinite loop: loop { body }
                    // Creates: entry → header → body → header
                    //                     ↓
                    //                   exit (for break)

                    use zyntax_typed_ast::typed_ast::TypedLoop;

                    match loop_stmt {
                        TypedLoop::Infinite { body, .. } => {
                            let header_id = self.new_block_id();
                            let body_id = self.new_block_id();
                            let after_id = self.new_block_id();

                            // Current block jumps to header
                            all_blocks.push(TypedBasicBlock {
                                id: current_block_id,
                                label: None,
                                statements: std::mem::take(&mut current_statements),
                                terminator: TypedTerminator::Jump(header_id),
                                leaves_arms: Vec::new(),
                            });

                            // Header block (no condition, always enters body)
                            all_blocks.push(TypedBasicBlock {
                                id: header_id,
                                label: None,
                                statements: vec![],
                                terminator: TypedTerminator::Jump(body_id),
                                leaves_arms: Vec::new(),
                            });

                            // Push loop context for Break/Continue
                            self.loop_stack.push((header_id, after_id));

                            // Process body block
                            let (body_blocks, _, body_exit) =
                                self.split_at_control_flow(body, body_id, false)?;
                            all_blocks.extend(body_blocks);

                            // Pop loop context
                            self.loop_stack.pop();

                            // Make body block jump back to header (unless it has break/return)
                            if let Some(last_block) =
                                all_blocks.iter_mut().rev().find(|b| b.id == body_exit)
                            {
                                if matches!(last_block.terminator, TypedTerminator::Unreachable) {
                                    last_block.terminator = TypedTerminator::Jump(header_id);
                                }
                            }

                            // Continue with after block
                            current_statements = Vec::new();
                            current_block_id = after_id;
                            exit_id = after_id;
                        }
                        TypedLoop::ForEach {
                            pattern,
                            iterator,
                            body,
                        } => {
                            // For-each loop: for item in collection
                            // Similar to While: entry → header → body → header → exit
                            // Header evaluates iterator.next(), body processes item

                            let header_id = self.new_block_id();
                            let body_id = self.new_block_id();
                            let after_id = self.new_block_id();

                            // Current block jumps to header
                            all_blocks.push(TypedBasicBlock {
                                id: current_block_id,
                                label: None,
                                statements: std::mem::take(&mut current_statements),
                                terminator: TypedTerminator::Jump(header_id),
                                leaves_arms: Vec::new(),
                            });

                            // Header block (iterator logic will be handled by SSA builder)
                            // For now, we model it as: if iterator.has_next() then body else exit
                            // The actual iterator protocol will be implemented in SSA/HIR lowering
                            all_blocks.push(TypedBasicBlock {
                                id: header_id,
                                label: None,
                                statements: vec![],
                                // TODO: Create proper iterator condition expression
                                // For now, treat as unconditional to body (will be fixed in SSA)
                                terminator: TypedTerminator::Jump(body_id),
                                leaves_arms: Vec::new(),
                            });

                            // Push loop context
                            self.loop_stack.push((header_id, after_id));

                            // Process body block
                            let (body_blocks, _, body_exit) =
                                self.split_at_control_flow(body, body_id, false)?;
                            all_blocks.extend(body_blocks);

                            // Pop loop context
                            self.loop_stack.pop();

                            // Body loops back to header
                            if let Some(last_block) =
                                all_blocks.iter_mut().rev().find(|b| b.id == body_exit)
                            {
                                if matches!(last_block.terminator, TypedTerminator::Unreachable) {
                                    last_block.terminator = TypedTerminator::Jump(header_id);
                                }
                            }

                            // Continue with after block
                            current_statements = Vec::new();
                            current_block_id = after_id;
                            exit_id = after_id;
                        }

                        TypedLoop::ForCStyle {
                            init,
                            condition,
                            update,
                            body,
                        } => {
                            // C-style for: for (init; condition; update) body
                            // Structure: entry → init → header → body → update → header → exit
                            //                              ↓
                            //                            exit

                            // Process init statement first (if present)
                            if let Some(init_stmt) = init {
                                current_statements.push(Cow::Borrowed(&**init_stmt));
                            }

                            let header_id = self.new_block_id();
                            let body_id = self.new_block_id();
                            let update_id = self.new_block_id();
                            let after_id = self.new_block_id();

                            // Current block (with init) jumps to header
                            all_blocks.push(TypedBasicBlock {
                                id: current_block_id,
                                label: None,
                                statements: std::mem::take(&mut current_statements),
                                terminator: TypedTerminator::Jump(header_id),
                                leaves_arms: Vec::new(),
                            });

                            // Header evaluates condition
                            if let Some(cond) = condition {
                                all_blocks.push(TypedBasicBlock {
                                    id: header_id,
                                    label: None,
                                    statements: vec![],
                                    terminator: TypedTerminator::CondBranch {
                                        condition: Cow::Borrowed(&**cond),
                                        true_target: body_id,
                                        false_target: after_id,
                                    },
                                    leaves_arms: Vec::new(),
                                });
                            } else {
                                // No condition = infinite loop (like while(true))
                                all_blocks.push(TypedBasicBlock {
                                    id: header_id,
                                    label: None,
                                    statements: vec![],
                                    terminator: TypedTerminator::Jump(body_id),
                                    leaves_arms: Vec::new(),
                                });
                            }

                            // Push loop context (continue goes to update, not header)
                            self.loop_stack.push((update_id, after_id));

                            // Process body
                            let (body_blocks, _, body_exit) =
                                self.split_at_control_flow(body, body_id, false)?;
                            all_blocks.extend(body_blocks);

                            // Pop loop context
                            self.loop_stack.pop();

                            // Body goes to update block
                            if let Some(last_block) =
                                all_blocks.iter_mut().rev().find(|b| b.id == body_exit)
                            {
                                if matches!(last_block.terminator, TypedTerminator::Unreachable) {
                                    last_block.terminator = TypedTerminator::Jump(update_id);
                                }
                            }

                            // Update block executes update expression and loops back to header
                            let mut update_statements = vec![];
                            if let Some(upd) = update {
                                // Update expression becomes a statement in the block
                                update_statements.push(Cow::Owned(typed_node(
                                    zyntax_typed_ast::typed_ast::TypedStatement::Expression(
                                        upd.clone(),
                                    ),
                                    upd.ty.clone(),
                                    upd.span,
                                )));
                            }

                            all_blocks.push(TypedBasicBlock {
                                id: update_id,
                                label: None,
                                statements: update_statements,
                                terminator: TypedTerminator::Jump(header_id),
                                leaves_arms: Vec::new(),
                            });

                            // Continue with after block
                            current_statements = Vec::new();
                            current_block_id = after_id;
                            exit_id = after_id;
                        }

                        TypedLoop::While { condition, body } => {
                            // While loop inside Loop enum
                            // Same structure as TypedStatement::While
                            let header_id = self.new_block_id();
                            let body_id = self.new_block_id();
                            let after_id = self.new_block_id();

                            all_blocks.push(TypedBasicBlock {
                                id: current_block_id,
                                label: None,
                                statements: std::mem::take(&mut current_statements),
                                terminator: TypedTerminator::Jump(header_id),
                                leaves_arms: Vec::new(),
                            });

                            all_blocks.push(TypedBasicBlock {
                                id: header_id,
                                label: None,
                                statements: vec![],
                                terminator: TypedTerminator::CondBranch {
                                    condition: Cow::Borrowed(&**condition),
                                    true_target: body_id,
                                    false_target: after_id,
                                },
                                leaves_arms: Vec::new(),
                            });

                            self.loop_stack.push((header_id, after_id));
                            let (body_blocks, _, body_exit) =
                                self.split_at_control_flow(body, body_id, false)?;
                            all_blocks.extend(body_blocks);
                            self.loop_stack.pop();

                            if let Some(last_block) =
                                all_blocks.iter_mut().rev().find(|b| b.id == body_exit)
                            {
                                if matches!(last_block.terminator, TypedTerminator::Unreachable) {
                                    last_block.terminator = TypedTerminator::Jump(header_id);
                                }
                            }

                            current_statements = Vec::new();
                            current_block_id = after_id;
                            exit_id = after_id;
                        }

                        TypedLoop::DoWhile { body, condition } => {
                            // Do-while: body executes at least once, then checks condition
                            // Structure: entry → body → header → body (if true) → exit (if false)

                            let body_id = self.new_block_id();
                            let header_id = self.new_block_id();
                            let after_id = self.new_block_id();

                            // Entry jumps directly to body (executes at least once)
                            all_blocks.push(TypedBasicBlock {
                                id: current_block_id,
                                label: None,
                                statements: std::mem::take(&mut current_statements),
                                terminator: TypedTerminator::Jump(body_id),
                                leaves_arms: Vec::new(),
                            });

                            self.loop_stack.push((header_id, after_id));
                            let (body_blocks, _, body_exit) =
                                self.split_at_control_flow(body, body_id, false)?;
                            all_blocks.extend(body_blocks);
                            self.loop_stack.pop();

                            // Body goes to header for condition check
                            if let Some(last_block) =
                                all_blocks.iter_mut().rev().find(|b| b.id == body_exit)
                            {
                                if matches!(last_block.terminator, TypedTerminator::Unreachable) {
                                    last_block.terminator = TypedTerminator::Jump(header_id);
                                }
                            }

                            // Header checks condition: true = loop back to body, false = exit
                            all_blocks.push(TypedBasicBlock {
                                id: header_id,
                                label: None,
                                statements: vec![],
                                terminator: TypedTerminator::CondBranch {
                                    condition: Cow::Borrowed(&**condition),
                                    true_target: body_id,
                                    false_target: after_id,
                                },
                                leaves_arms: Vec::new(),
                            });

                            current_statements = Vec::new();
                            current_block_id = after_id;
                            exit_id = after_id;
                        }
                    }
                }

                TypedStatement::For(for_stmt) => {
                    // Try to desugar `for i in range(start, end)` into a C-style for loop.
                    // Extract loop variable name from pattern.
                    let loop_var = match &for_stmt.pattern.node {
                        TypedPattern::Identifier { name, .. } => Some(*name),
                        _ => None,
                    };

                    // A counted loop, spelled either way a frontend spells
                    // one: `range(end)`, `range(start, end)`,
                    // `range(start, end, step)`, or the language's own
                    // `start..end` / `start..=end`. Anything else is gone
                    // through by position.
                    let counted = counted_loop_bounds(&for_stmt.iterator);
                    if let (Some(var_name), Some(bounds)) = (loop_var, counted) {
                        let span = for_stmt.iterator.span;
                        let CountedLoop {
                            start: start_expr,
                            end: end_expr,
                            step: step_expr,
                            inclusive,
                        } = bounds;

                        let ty = start_expr.ty.clone();
                        let var = |name: InternedString| {
                            typed_node(TypedExpression::Variable(name), ty.clone(), span)
                        };
                        let int_lit = |v: i128| {
                            typed_node(
                                TypedExpression::Literal(
                                    zyntax_typed_ast::typed_ast::TypedLiteral::Integer(v),
                                ),
                                ty.clone(),
                                span,
                            )
                        };
                        let bind = |name: InternedString, value: TypedNode<TypedExpression>| {
                            typed_node(
                                TypedStatement::Let(zyntax_typed_ast::typed_ast::TypedLet {
                                    name,
                                    ty: value.ty.clone(),
                                    mutability: zyntax_typed_ast::Mutability::Mutable,
                                    initializer: Some(Box::new(value)),
                                    span,
                                }),
                                Type::Primitive(zyntax_typed_ast::PrimitiveType::Unit),
                                span,
                            )
                        };
                        let binary = |op: zyntax_typed_ast::typed_ast::BinaryOp,
                                      l: TypedNode<TypedExpression>,
                                      r: TypedNode<TypedExpression>,
                                      out_ty: Type| {
                            typed_node(
                                TypedExpression::Binary(zyntax_typed_ast::typed_ast::TypedBinary {
                                    op,
                                    left: Box::new(l),
                                    right: Box::new(r),
                                }),
                                out_ty,
                                span,
                            )
                        };
                        use zyntax_typed_ast::typed_ast::BinaryOp as Op;
                        let bool_ty = Type::Primitive(zyntax_typed_ast::PrimitiveType::Bool);

                        // The bounds are evaluated once, before the loop,
                        // into locals of the loop's own. Python and every
                        // range-loop language read them once.
                        let end_name = self.hidden_name("end", var_name);
                        current_statements.push(Cow::Owned(bind(var_name, start_expr.clone())));
                        current_statements.push(Cow::Owned(bind(end_name, end_expr)));

                        // A literal step decides the comparison here; any
                        // other step is bound and tested for sign at run time,
                        // since counting down to `end` means `i > end`.
                        let literal_step = step_expr.as_ref().and_then(|s| match &s.node {
                            TypedExpression::Literal(
                                zyntax_typed_ast::typed_ast::TypedLiteral::Integer(v),
                            ) => Some(*v),
                            TypedExpression::Unary(zyntax_typed_ast::typed_ast::TypedUnary {
                                op: zyntax_typed_ast::typed_ast::UnaryOp::Minus,
                                operand,
                            }) => match &operand.node {
                                TypedExpression::Literal(
                                    zyntax_typed_ast::typed_ast::TypedLiteral::Integer(v),
                                ) => Some(-*v),
                                _ => None,
                            },
                            _ => None,
                        });
                        let up = if inclusive { Op::Le } else { Op::Lt };
                        let down = if inclusive { Op::Ge } else { Op::Gt };
                        let (cond_expr, step) = match (step_expr, literal_step) {
                            (None, _) => (
                                binary(up, var(var_name), var(end_name), bool_ty.clone()),
                                int_lit(1),
                            ),
                            (Some(step), Some(v)) => (
                                binary(
                                    if v < 0 { down } else { up },
                                    var(var_name),
                                    var(end_name),
                                    bool_ty.clone(),
                                ),
                                step,
                            ),
                            (Some(step), None) => {
                                let step_name = self.hidden_name("step", var_name);
                                current_statements.push(Cow::Owned(bind(step_name, step)));
                                let zero = int_lit(0);
                                let ascending = binary(
                                    Op::And,
                                    binary(Op::Gt, var(step_name), zero.clone(), bool_ty.clone()),
                                    binary(up, var(var_name), var(end_name), bool_ty.clone()),
                                    bool_ty.clone(),
                                );
                                let descending = binary(
                                    Op::And,
                                    binary(Op::Lt, var(step_name), zero, bool_ty.clone()),
                                    binary(down, var(var_name), var(end_name), bool_ty.clone()),
                                    bool_ty.clone(),
                                );
                                (
                                    binary(Op::Or, ascending, descending, bool_ty.clone()),
                                    var(step_name),
                                )
                            }
                        };

                        // Update: i = i + step
                        let update_expr = binary(
                            Op::Assign,
                            var(var_name),
                            binary(Op::Add, var(var_name), step, ty.clone()),
                            ty.clone(),
                        );

                        let after_id = self.split_counted_loop(
                            &mut all_blocks,
                            current_block_id,
                            std::mem::take(&mut current_statements),
                            cond_expr,
                            None,
                            update_expr,
                            &for_stmt.body,
                        )?;
                        current_block_id = after_id;
                        exit_id = after_id;
                    } else if let Some(var_name) = loop_var {
                        let steps = self.sequence_steps(var_name, &for_stmt.iterator);
                        current_statements.extend(steps.before.into_iter().map(Cow::Owned));
                        let after_id = self.split_counted_loop(
                            &mut all_blocks,
                            current_block_id,
                            std::mem::take(&mut current_statements),
                            steps.more,
                            Some(steps.element),
                            steps.next,
                            &for_stmt.body,
                        )?;
                        current_block_id = after_id;
                        exit_id = after_id;
                    } else {
                        return Err(crate::CompilerError::Lowering(format!(
                            "the variable of a `for` loop must be a plain name (at {:?})",
                            for_stmt.iterator.span
                        )));
                    }
                }

                TypedStatement::ForCStyle(for_c_stmt) => {
                    // C-style for loop (separate statement type)
                    // Same structure as TypedLoop::ForCStyle

                    // Process init
                    if let Some(init_stmt) = &for_c_stmt.init {
                        current_statements.push(Cow::Borrowed(&**init_stmt));
                    }

                    let header_id = self.new_block_id();
                    let body_id = self.new_block_id();
                    let update_id = self.new_block_id();
                    let after_id = self.new_block_id();

                    all_blocks.push(TypedBasicBlock {
                        id: current_block_id,
                        label: None,
                        statements: std::mem::take(&mut current_statements),
                        terminator: TypedTerminator::Jump(header_id),
                        leaves_arms: Vec::new(),
                    });

                    // Header with condition
                    if let Some(cond) = &for_c_stmt.condition {
                        all_blocks.push(TypedBasicBlock {
                            id: header_id,
                            label: None,
                            statements: vec![],
                            terminator: TypedTerminator::CondBranch {
                                condition: Cow::Borrowed(&**cond),
                                true_target: body_id,
                                false_target: after_id,
                            },
                            leaves_arms: Vec::new(),
                        });
                    } else {
                        all_blocks.push(TypedBasicBlock {
                            id: header_id,
                            label: None,
                            statements: vec![],
                            terminator: TypedTerminator::Jump(body_id),
                            leaves_arms: Vec::new(),
                        });
                    }

                    self.loop_stack.push((update_id, after_id));
                    let (body_blocks, _, body_exit) =
                        self.split_at_control_flow(&for_c_stmt.body, body_id, false)?;
                    all_blocks.extend(body_blocks);
                    self.loop_stack.pop();

                    if let Some(last_block) =
                        all_blocks.iter_mut().rev().find(|b| b.id == body_exit)
                    {
                        if matches!(last_block.terminator, TypedTerminator::Unreachable) {
                            last_block.terminator = TypedTerminator::Jump(update_id);
                        }
                    }

                    // Update block
                    let mut update_statements = vec![];
                    if let Some(upd) = &for_c_stmt.update {
                        update_statements.push(Cow::Owned(typed_node(
                            zyntax_typed_ast::typed_ast::TypedStatement::Expression(upd.clone()),
                            upd.ty.clone(),
                            upd.span,
                        )));
                    }

                    all_blocks.push(TypedBasicBlock {
                        id: update_id,
                        label: None,
                        statements: update_statements,
                        terminator: TypedTerminator::Jump(header_id),
                        leaves_arms: Vec::new(),
                    });

                    current_statements = Vec::new();
                    current_block_id = after_id;
                    exit_id = after_id;
                }

                TypedStatement::Block(block) => {
                    // Close current block before processing nested block
                    let block_entry_id = self.new_block_id();
                    let after_block_id = self.new_block_id();

                    all_blocks.push(TypedBasicBlock {
                        id: current_block_id,
                        label: None,
                        statements: std::mem::take(&mut current_statements),
                        terminator: TypedTerminator::Jump(block_entry_id),
                        leaves_arms: Vec::new(),
                    });

                    // Nested block - recursively process
                    let (block_blocks, _, block_exit) =
                        self.split_at_control_flow(block, block_entry_id, false)?;

                    // Add all blocks from the nested block
                    all_blocks.extend(block_blocks);

                    // Make the block exit jump to the continuation block
                    if let Some(last_block) =
                        all_blocks.iter_mut().rev().find(|b| b.id == block_exit)
                    {
                        if matches!(last_block.terminator, TypedTerminator::Unreachable) {
                            last_block.terminator = TypedTerminator::Jump(after_block_id);
                        }
                    }

                    // Continue after the nested block with a fresh block
                    current_statements = Vec::new();
                    current_block_id = after_block_id;
                    exit_id = after_block_id;
                }

                TypedStatement::With(with_stmt) => {
                    // `with H { body }` — for this slice, lower the body
                    // like a nested block so it executes. Single-handler
                    // performs already resolve correctly via static
                    // dispatch, so this is behaviourally correct today.
                    //
                    // NEXT SLICE: emit `__zyntax_effect_push_handler` at
                    // `with_entry_id` and `__zyntax_effect_pop_handler`
                    // on every exit edge out of `with_exit` (via the
                    // shared ScopeExitEmitter) so handler scoping becomes
                    // regional. The entry/exit boundary is kept distinct
                    // here precisely so that insertion has a home.
                    let with_entry_id = self.new_block_id();
                    let after_with_id = self.new_block_id();

                    all_blocks.push(TypedBasicBlock {
                        id: current_block_id,
                        label: None,
                        statements: std::mem::take(&mut current_statements),
                        terminator: TypedTerminator::Jump(with_entry_id),
                        leaves_arms: Vec::new(),
                    });

                    let (with_blocks, _, with_exit) =
                        self.split_at_control_flow(&with_stmt.body, with_entry_id, false)?;
                    // A jump out goes to a loop around the scope or to a
                    // label.
                    let mut exits = vec![after_with_id];
                    exits.extend(self.loop_stack.iter().flat_map(|&(h, e)| [h, e]));
                    exits.extend(with_blocks.iter().filter_map(|b| match b.terminator {
                        TypedTerminator::Jump(target)
                            if !with_blocks.iter().any(|b| b.id == target) =>
                        {
                            Some(target)
                        }
                        _ => None,
                    }));
                    all_blocks.extend(with_blocks);

                    if let Some(last_block) =
                        all_blocks.iter_mut().rev().find(|b| b.id == with_exit)
                    {
                        if matches!(last_block.terminator, TypedTerminator::Unreachable) {
                            last_block.terminator = TypedTerminator::Jump(after_with_id);
                        }
                    }

                    // Single handler today (`Vec` in the typed AST is for
                    // forward-compat); record it for the push/pop pass.
                    if let Some(handler) = with_stmt.handlers.first() {
                        self.with_scopes.push(WithScopeInfo {
                            handler_name: handler.name,
                            entry: with_entry_id,
                            exits,
                        });
                    }

                    current_statements = Vec::new();
                    current_block_id = after_with_id;
                    exit_id = after_with_id;
                }

                TypedStatement::Expression(expr) => {
                    // A block used as a statement is split like a block
                    // statement: the statements so far close into a block
                    // that jumps into it, and what follows continues in a
                    // fresh block after it. The recursion must not reuse
                    // the current id, which is already claimed by the
                    // statements before the block.
                    if let TypedExpression::Block(block) = &expr.node {
                        let block_entry_id = self.new_block_id();
                        let after_block_id = self.new_block_id();
                        all_blocks.push(TypedBasicBlock {
                            id: current_block_id,
                            label: None,
                            statements: std::mem::take(&mut current_statements),
                            terminator: TypedTerminator::Jump(block_entry_id),
                            leaves_arms: Vec::new(),
                        });
                        let (block_blocks, _, block_exit) =
                            self.split_at_control_flow(block, block_entry_id, false)?;
                        all_blocks.extend(block_blocks);
                        if let Some(last_block) =
                            all_blocks.iter_mut().rev().find(|b| b.id == block_exit)
                        {
                            if matches!(last_block.terminator, TypedTerminator::Unreachable) {
                                last_block.terminator = TypedTerminator::Jump(after_block_id);
                            }
                        }
                        current_statements = Vec::new();
                        current_block_id = after_block_id;
                        exit_id = after_block_id;
                    } else {
                        current_statements.push(Cow::Borrowed(stmt));
                    }
                }

                // A label starts its own block, which the statements
                // before it fall into; a goto ends its block with a
                // jump there and what follows is unreached.
                TypedStatement::Label(name) => {
                    let label_id = self.label_block(*name);
                    all_blocks.push(TypedBasicBlock {
                        id: current_block_id,
                        label: None,
                        statements: std::mem::take(&mut current_statements),
                        terminator: TypedTerminator::Jump(label_id),
                        leaves_arms: Vec::new(),
                    });
                    current_statements = Vec::new();
                    current_block_id = label_id;
                    exit_id = label_id;
                }

                TypedStatement::Goto(name) => {
                    let label_id = self.label_block(*name);
                    all_blocks.push(TypedBasicBlock {
                        id: current_block_id,
                        label: None,
                        statements: std::mem::take(&mut current_statements),
                        terminator: TypedTerminator::Jump(label_id),
                        leaves_arms: Vec::new(),
                    });
                    let unreachable_id = self.new_block_id();
                    current_statements = Vec::new();
                    current_block_id = unreachable_id;
                }

                TypedStatement::Break(value_opt) => {
                    // Break jumps to loop exit
                    if let Some(&(_header_id, exit_id)) = self.loop_stack.last() {
                        all_blocks.push(TypedBasicBlock {
                            id: current_block_id,
                            label: None,
                            statements: std::mem::take(&mut current_statements),
                            terminator: TypedTerminator::Jump(exit_id),
                            leaves_arms: Vec::new(),
                        });

                        // Create a new unreachable block for any statements after break
                        let unreachable_id = self.new_block_id();
                        current_statements = Vec::new();
                        current_block_id = unreachable_id;
                        // Don't update exit_id - break already jumped
                    } else {
                        // Break outside loop - treat as error or unreachable
                        // For now, just add to current block and let type checker catch it
                        current_statements.push(Cow::Borrowed(stmt));
                    }
                }

                TypedStatement::Continue => {
                    log::debug!(
                        "[CFG] Continue: current_block={:?} with {} stmts",
                        current_block_id,
                        current_statements.len()
                    );
                    // Continue jumps to loop header
                    if let Some(&(header_id, _exit_id)) = self.loop_stack.last() {
                        log::debug!("[CFG] Continue: jumping to header={:?}", header_id);
                        all_blocks.push(TypedBasicBlock {
                            id: current_block_id,
                            label: None,
                            statements: std::mem::take(&mut current_statements),
                            terminator: TypedTerminator::Jump(header_id),
                            leaves_arms: Vec::new(),
                        });

                        // Create a new unreachable block for any statements after continue
                        let unreachable_id = self.new_block_id();
                        log::debug!(
                            "[CFG] Continue: created unreachable block={:?}",
                            unreachable_id
                        );
                        current_statements = Vec::new();
                        current_block_id = unreachable_id;
                    } else {
                        // Continue outside loop
                        current_statements.push(Cow::Borrowed(stmt));
                    }
                }

                TypedStatement::Match(match_stmt) => {
                    // The entry block evaluates the scrutinee, once, and
                    // each arm tests it in turn:
                    //
                    //   entry -> test1 -> (guard1) -> body1 -> merge
                    //              |         |
                    //            test2 <-----+
                    //              |
                    //            no match
                    //
                    // The entry block's id names the match for the blocks
                    // that test its value.
                    let match_id = current_block_id;
                    let merge_id = self.new_block_id();
                    let first_test_id = self.new_block_id();

                    let mut entry_statements = std::mem::take(&mut current_statements);
                    entry_statements.push(Cow::Borrowed(stmt));

                    all_blocks.push(TypedBasicBlock {
                        id: current_block_id,
                        label: None,
                        statements: entry_statements,
                        terminator: TypedTerminator::Jump(first_test_id),
                        leaves_arms: Vec::new(),
                    });

                    let mut test_id = first_test_id;
                    for (arm_index, arm) in match_stmt.arms.iter().enumerate() {
                        let body_id = self.new_block_id();
                        let next_test_id = self.new_block_id();

                        // A guard reads what the pattern bound, so it is
                        // evaluated once the pattern has matched.
                        let matched_id = if arm.guard.is_some() {
                            self.new_block_id()
                        } else {
                            body_id
                        };
                        all_blocks.push(TypedBasicBlock {
                            id: test_id,
                            label: None,
                            statements: vec![],
                            terminator: TypedTerminator::PatternTest {
                                match_id,
                                pattern: &arm.pattern,
                                body: body_id,
                                true_target: matched_id,
                                false_target: next_test_id,
                            },
                            leaves_arms: Vec::new(),
                        });
                        if let Some(guard) = &arm.guard {
                            all_blocks.push(TypedBasicBlock {
                                id: matched_id,
                                label: None,
                                statements: vec![],
                                terminator: TypedTerminator::CondBranch {
                                    condition: Cow::Borrowed(&**guard),
                                    true_target: body_id,
                                    false_target: next_test_id,
                                },
                                leaves_arms: Vec::new(),
                            });
                        }

                        // A last statement that transfers control ends the
                        // body itself, so no edge to the merge is made: the
                        // `break` arm of a desugared `while let` leaves the
                        // loop.
                        let (body_stmts, body_terminator) = match &arm.body.node {
                            TypedExpression::Block(block) => {
                                if let Some(last_stmt) = block.statements.last() {
                                    let prefix = ArmBody::Statements(
                                        &block.statements[..block.statements.len() - 1],
                                    );
                                    match &last_stmt.node {
                                        TypedStatement::Return(ret_expr) => (
                                            prefix,
                                            TypedTerminator::Return(
                                                ret_expr.as_deref().map(Cow::Borrowed),
                                            ),
                                        ),
                                        TypedStatement::Break(_) => {
                                            let target = self
                                                .loop_stack
                                                .last()
                                                .map(|&(_h, e)| e)
                                                .unwrap_or(merge_id);
                                            (prefix, TypedTerminator::Jump(target))
                                        }
                                        TypedStatement::Continue => {
                                            let target = self
                                                .loop_stack
                                                .last()
                                                .map(|&(h, _e)| h)
                                                .unwrap_or(merge_id);
                                            (prefix, TypedTerminator::Jump(target))
                                        }
                                        _ => (
                                            ArmBody::Statements(&block.statements),
                                            TypedTerminator::Jump(merge_id),
                                        ),
                                    }
                                } else {
                                    (ArmBody::Statements(&[]), TypedTerminator::Jump(merge_id))
                                }
                            }
                            _ => {
                                let body_stmt = typed_node(
                                    TypedStatement::Expression(arm.body.clone()),
                                    arm.body.ty.clone(),
                                    arm.body.span,
                                );
                                (
                                    ArmBody::Expression(body_stmt),
                                    TypedTerminator::Jump(merge_id),
                                )
                            }
                        };

                        let (mut body_blocks, _, body_exit) = match body_stmts {
                            ArmBody::Statements(statements) => {
                                self.split_statements(statements, body_id, false)?
                            }
                            ArmBody::Expression(statement) => {
                                self.single_statement_block(Cow::Owned(statement), body_id)
                            }
                        };
                        if let Some(exit) = body_blocks.iter_mut().find(|b| b.id == body_exit) {
                            if matches!(exit.terminator, TypedTerminator::Unreachable) {
                                exit.terminator = body_terminator;
                            }
                        }
                        // What the arm bound ends with it, by whichever
                        // jump control leaves.
                        let own: std::collections::HashSet<HirId> =
                            body_blocks.iter().map(|b| b.id).collect();
                        for block in &mut body_blocks {
                            if matches!(&block.terminator, TypedTerminator::Jump(t) if !own.contains(t))
                            {
                                block.leaves_arms.push((match_id, arm_index));
                            }
                        }
                        all_blocks.extend(body_blocks);

                        test_id = next_test_id;
                    }

                    all_blocks.push(TypedBasicBlock {
                        id: test_id,
                        label: None,
                        statements: vec![],
                        terminator: TypedTerminator::NoMatch(match_id),
                        leaves_arms: Vec::new(),
                    });

                    // Continue with merge block
                    current_statements = Vec::new();
                    current_block_id = merge_id;
                    exit_id = merge_id;
                }

                TypedStatement::Return(expr) => {
                    // Current block ends with return
                    all_blocks.push(TypedBasicBlock {
                        id: current_block_id,
                        label: None,
                        statements: std::mem::take(&mut current_statements),
                        terminator: TypedTerminator::Return(expr.as_deref().map(Cow::Borrowed)),
                        leaves_arms: Vec::new(),
                    });

                    // No more processing after return
                    exit_id = current_block_id;
                    return Ok((all_blocks, entry_id, exit_id));
                }

                _ => {
                    // Regular statement - add to current block
                    current_statements.push(Cow::Borrowed(stmt));
                }
            }
        }

        // Always create a final block if we have a current_block_id that hasn't been added yet
        // This handles the case where control flow statements leave us with an empty continuation block
        log::debug!(
            "[CFG] End: current_block={:?}, current_statements={}, exit={:?}",
            current_block_id,
            current_statements.len(),
            exit_id
        );
        if !all_blocks.iter().any(|b| b.id == current_block_id) {
            log::debug!(
                "[CFG] End: creating final block with {} statements",
                current_statements.len()
            );

            // Special case: If this is a function body and has exactly one statement that's an expression,
            // treat it as an implicit return. This handles cases like:
            //   fn add(self, rhs: Tensor) -> Tensor { extern tensor_add(self, rhs) }
            // where the single expression should be returned.
            // Do NOT apply this to blocks inside control flow (if, match, etc.) - those should not implicitly return.
            // A statement of no value (a call for its effect) is not a
            // return: the block ends as any other, and the function's
            // own return follows.
            let returns_value = is_function_body
                && current_statements.len() == 1
                && matches!(
                    &current_statements[0].node,
                    TypedStatement::Expression(expr) if !matches!(
                        expr.ty,
                        Type::Primitive(zyntax_typed_ast::type_registry::PrimitiveType::Unit)
                    )
                );
            let (final_statements, terminator) = if returns_value {
                // Single expression in function body - implicitly return it
                let value = match current_statements.pop() {
                    Some(Cow::Borrowed(TypedNode {
                        node: TypedStatement::Expression(expr),
                        ..
                    })) => Cow::Borrowed(&**expr),
                    Some(Cow::Owned(TypedNode {
                        node: TypedStatement::Expression(expr),
                        ..
                    })) => Cow::Owned(*expr),
                    _ => unreachable!("the one statement is an expression"),
                };
                (vec![], TypedTerminator::Return(Some(value)))
            } else {
                // Multiple statements, no statements, or not a function body - keep as unreachable
                (current_statements, TypedTerminator::Unreachable)
            };

            all_blocks.push(TypedBasicBlock {
                id: current_block_id,
                label: None,
                statements: final_statements,
                terminator,
                leaves_arms: Vec::new(),
            });
            exit_id = current_block_id;
        } else {
            log::debug!("[CFG] End: current_block already exists, not creating");
        }

        log::debug!(
            "[CFG] Returning: {} blocks, entry={:?}, exit={:?}",
            all_blocks.len(),
            entry_id,
            exit_id
        );
        Ok((all_blocks, entry_id, exit_id))
    }
}

/// The length of what a loop goes over, asked of it as a method no program
/// can name.
pub(crate) const LOOP_LENGTH: &str = "length of a loop";

/// What a loop over a sequence does.
struct SequenceSteps {
    before: Vec<TypedNode<TypedStatement>>,
    /// Whether there is another element.
    more: TypedNode<TypedExpression>,
    /// Binds the loop's variable to the one it has come to.
    element: TypedNode<TypedStatement>,
    next: TypedNode<TypedExpression>,
}

/// The bounds of a counted loop, however the frontend wrote it.
struct CountedLoop {
    start: TypedNode<TypedExpression>,
    end: TypedNode<TypedExpression>,
    step: Option<TypedNode<TypedExpression>>,
    inclusive: bool,
}

/// `range(...)` with one to three arguments, or a range expression.
/// `None` for anything else.
fn counted_loop_bounds(iter: &TypedNode<TypedExpression>) -> Option<CountedLoop> {
    let zero = |span: Span| {
        typed_node(
            TypedExpression::Literal(zyntax_typed_ast::typed_ast::TypedLiteral::Integer(0)),
            Type::Primitive(zyntax_typed_ast::PrimitiveType::I64),
            span,
        )
    };
    match &iter.node {
        TypedExpression::Range(r) => Some(CountedLoop {
            start: r
                .start
                .as_deref()
                .cloned()
                .unwrap_or_else(|| zero(iter.span)),
            end: r.end.as_deref()?.clone(),
            step: None,
            inclusive: r.inclusive,
        }),
        TypedExpression::Call(call) => {
            let TypedExpression::Variable(name) = &call.callee.node else {
                return None;
            };
            if name.as_str() != Some("range") {
                return None;
            }
            let (start, end, step) = match call.positional_args.as_slice() {
                [end] => (zero(iter.span), end.clone(), None),
                [start, end] => (start.clone(), end.clone(), None),
                [start, end, step] => (start.clone(), end.clone(), Some(step.clone())),
                _ => return None,
            };
            Some(CountedLoop {
                start,
                end,
                step,
                inclusive: false,
            })
        }
        _ => None,
    }
}

/// What [`visit_nested_statements`] and [`visit_nested_expression`] meet.
pub(crate) enum Nested<'a> {
    Expr(&'a TypedNode<TypedExpression>),
    Stmt(&'a TypedNode<TypedStatement>),
    /// A loop body begins; what follows up to the matching end is in it.
    LoopBodyStart,
    LoopBodyEnd,
}

/// Visit `stmts` and everything nested in them, statements and
/// expressions both, in source order. Closure bodies are functions of
/// their own and are not entered. A loop's condition, iterator and
/// update are visited outside its body, as they are split.
pub(crate) fn visit_nested_statements<'a>(
    stmts: &'a [TypedNode<TypedStatement>],
    f: &mut dyn FnMut(Nested<'a>),
) {
    use zyntax_typed_ast::typed_ast::TypedLoop;
    let body = |b: &'a TypedBlock, f: &mut dyn FnMut(Nested<'a>)| {
        f(Nested::LoopBodyStart);
        visit_nested_statements(&b.statements, f);
        f(Nested::LoopBodyEnd);
    };
    for stmt in stmts {
        f(Nested::Stmt(stmt));
        match &stmt.node {
            TypedStatement::Let(l) => {
                if let Some(init) = &l.initializer {
                    visit_nested_expression(init, f);
                }
            }
            TypedStatement::LetPattern(l) => visit_nested_expression(&l.initializer, f),
            TypedStatement::Expression(e) | TypedStatement::Yield(e) | TypedStatement::Throw(e) => {
                visit_nested_expression(e, f)
            }
            TypedStatement::Return(Some(e)) | TypedStatement::Break(Some(e)) => {
                visit_nested_expression(e, f)
            }
            TypedStatement::If(i) => {
                visit_nested_expression(&i.condition, f);
                visit_nested_statements(&i.then_block.statements, f);
                if let Some(e) = &i.else_block {
                    visit_nested_statements(&e.statements, f);
                }
            }
            TypedStatement::While(w) => {
                visit_nested_expression(&w.condition, f);
                body(&w.body, f);
            }
            TypedStatement::For(l) => {
                visit_nested_expression(&l.iterator, f);
                body(&l.body, f);
            }
            TypedStatement::ForCStyle(l) => {
                if let Some(init) = &l.init {
                    visit_nested_statements(std::slice::from_ref(&**init), f);
                }
                for e in [&l.condition, &l.update].into_iter().flatten() {
                    visit_nested_expression(e, f);
                }
                body(&l.body, f);
            }
            TypedStatement::Loop(l) => match l {
                TypedLoop::ForEach {
                    iterator, body: b, ..
                } => {
                    visit_nested_expression(iterator, f);
                    body(b, f);
                }
                TypedLoop::ForCStyle {
                    init,
                    condition,
                    update,
                    body: b,
                } => {
                    if let Some(init) = init {
                        visit_nested_statements(std::slice::from_ref(&**init), f);
                    }
                    for e in [condition, update].into_iter().flatten() {
                        visit_nested_expression(e, f);
                    }
                    body(b, f);
                }
                TypedLoop::While { condition, body: b }
                | TypedLoop::DoWhile { body: b, condition } => {
                    visit_nested_expression(condition, f);
                    body(b, f);
                }
                TypedLoop::Infinite { body: b } => body(b, f),
            },
            TypedStatement::Match(m) => {
                visit_nested_expression(&m.scrutinee, f);
                for arm in &m.arms {
                    if let Some(g) = &arm.guard {
                        visit_nested_expression(g, f);
                    }
                    visit_nested_expression(&arm.body, f);
                }
            }
            TypedStatement::Block(b) => visit_nested_statements(&b.statements, f),
            TypedStatement::With(w) => visit_nested_statements(&w.body.statements, f),
            TypedStatement::Return(None)
            | TypedStatement::Break(None)
            | TypedStatement::Continue
            | TypedStatement::Label(_)
            | TypedStatement::Goto(_)
            | TypedStatement::Try(_)
            | TypedStatement::Coroutine(_)
            | TypedStatement::Defer(_)
            | TypedStatement::Select(_) => {}
        }
    }
}

/// [`visit_nested_statements`] from an expression.
pub(crate) fn visit_nested_expression<'a>(
    expr: &'a TypedNode<TypedExpression>,
    f: &mut dyn FnMut(Nested<'a>),
) {
    f(Nested::Expr(expr));
    let mut each = |e: &'a TypedNode<TypedExpression>| visit_nested_expression(e, f);
    match &expr.node {
        TypedExpression::Binary(b) => {
            each(&b.left);
            each(&b.right);
        }
        TypedExpression::Unary(u) => each(&u.operand),
        TypedExpression::Call(c) => {
            each(&c.callee);
            for a in &c.positional_args {
                each(a);
            }
            for a in &c.named_args {
                each(&a.value);
            }
        }
        TypedExpression::MethodCall(m) => {
            each(&m.receiver);
            for a in &m.positional_args {
                each(a);
            }
            for a in &m.named_args {
                each(&a.value);
            }
        }
        TypedExpression::Field(field) => each(&field.object),
        TypedExpression::Index(i) => {
            each(&i.object);
            each(&i.index);
        }
        TypedExpression::Array(items) | TypedExpression::Tuple(items) => {
            for e in items {
                each(e);
            }
        }
        TypedExpression::Struct(s) => {
            for field in &s.fields {
                each(&field.value);
            }
        }
        TypedExpression::Match(m) => {
            each(&m.scrutinee);
            for arm in &m.arms {
                if let Some(g) = &arm.guard {
                    each(g);
                }
                each(&arm.body);
            }
        }
        TypedExpression::If(i) => {
            each(&i.condition);
            each(&i.then_branch);
            each(&i.else_branch);
        }
        TypedExpression::Cast(c) => each(&c.expr),
        TypedExpression::Await(e) | TypedExpression::Try(e) | TypedExpression::Dereference(e) => {
            each(e)
        }
        TypedExpression::Reference(r) => each(&r.expr),
        TypedExpression::Range(r) => {
            for e in [&r.start, &r.end].into_iter().flatten() {
                each(e);
            }
        }
        TypedExpression::Slice(s) => {
            each(&s.object);
            for e in [&s.start, &s.end, &s.step].into_iter().flatten() {
                each(e);
            }
        }
        TypedExpression::Block(b) => visit_nested_statements(&b.statements, f),
        TypedExpression::Compute(c) => {
            for a in &c.args {
                each(a);
            }
            visit_nested_statements(&c.body.statements, f);
        }
        TypedExpression::Lambda(_)
        | TypedExpression::Literal(_)
        | TypedExpression::Variable(_)
        | TypedExpression::ListComprehension(_)
        | TypedExpression::ImportModifier(_)
        | TypedExpression::Path(_) => {}
    }
}

/// Whether a `break`, and whether a `continue`, nested in the
/// expressions of `block` acts on the loop around the block: one no
/// loop inside the expression encloses. A `match` statement's arms are
/// blocks of their own, so only its scrutinee is looked in.
pub(crate) fn escaping_jumps(block: &TypedBasicBlock) -> (bool, bool) {
    let (mut breaks, mut continues, mut depth) = (false, false, 0usize);
    let mut f = |n: Nested<'_>| match n {
        Nested::LoopBodyStart => depth += 1,
        Nested::LoopBodyEnd => depth -= 1,
        Nested::Stmt(s) if depth == 0 => match s.node {
            TypedStatement::Break(_) => breaks = true,
            TypedStatement::Continue => continues = true,
            _ => {}
        },
        _ => {}
    };
    // Only what is nested in an expression counts: the block's own
    // statements hold no loop control, which splitting made jumps.
    for stmt in &block.statements {
        match &stmt.node {
            TypedStatement::Match(m) => visit_nested_expression(&m.scrutinee, &mut f),
            TypedStatement::Let(l) => {
                if let Some(init) = &l.initializer {
                    visit_nested_expression(init, &mut f);
                }
            }
            TypedStatement::LetPattern(l) => visit_nested_expression(&l.initializer, &mut f),
            TypedStatement::Expression(e) | TypedStatement::Yield(e) => {
                visit_nested_expression(e, &mut f)
            }
            _ => {}
        }
    }
    match &block.terminator {
        TypedTerminator::CondBranch { condition, .. } => visit_nested_expression(condition, &mut f),
        TypedTerminator::Return(Some(value)) => visit_nested_expression(value, &mut f),
        _ => {}
    }
    (breaks, continues)
}

impl Default for TypedCfgBuilder {
    fn default() -> Self {
        Self::new()
    }
}

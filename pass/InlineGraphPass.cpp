#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Analysis/CallGraph.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>

using namespace llvm;

static unsigned countInstructions(const Function &F) {
  unsigned n = 0;
  for (const auto &BB : F) n += BB.size();
  return n;
}

static unsigned maxLoopDepth(const Function &F, LoopInfo &LI) {
  unsigned d = 0;
  for (const auto &BB : F) d = std::max(d, LI.getLoopDepth(&BB));
  return d;
}

static unsigned callLoopDepth(const Instruction *I, LoopInfo &LI) {
  if (const Loop *L = LI.getLoopFor(I->getParent())) {
    return L->getLoopDepth();
  }
  return 0;
}

static bool isRecursive(const Function &F, CallGraph &CG) {
  CallGraphNode *N = CG[&F];
  for (const auto &E : *N) {
    if (E.second && E.second->getFunction() == &F) return true;
  }
  return false;
}

struct InlineGraphPass : PassInfoMixin<InlineGraphPass> {
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM) {
//    auto &CG = MAM.getResult<CallGraphAnalysis>(M);
//    auto &FAM = MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();

    std::unordered_map<std::string, int64_t> idx;
    int64_t nextIdx = 0;
    for (auto &F : M) {
      if (!F.isDeclaration()) idx[F.getName().str()] = nextIdx++;
    }

    json::Array nodes;
    json::Array edges;

    for (auto &F : M) {
      if (F.isDeclaration()) continue;
      // LoopInfo &LI = FAM.getResult<LoopAnalysis>(F);

      unsigned callSites = 0;
      for (auto &BB : F) {
        for (auto &I : BB) {
          if (isa<CallBase>(&I)) callSites++;
        }
      }

      json::Object node;
      node["name"] = F.getName().str();
      node["idx"] = idx[F.getName().str()];
      node["instr_count"] = (int64_t)countInstructions(F);
      node["num_args"] = (int64_t)F.arg_size();
      node["num_bbs"] = (int64_t)F.size();
      node["is_recursive"] = 0; //isRecursive(F, CG) ? 1 : 0;
      node["num_callsites"] = (int64_t)callSites;
      node["max_loop_depth"] = 0; // (int64_t)maxLoopDepth(F, LI);
      node["is_vararg"] = F.isVarArg() ? 1 : 0;
      node["linkage"] = (int64_t)F.getLinkage();
      nodes.push_back(std::move(node));

      for (auto &BB : F) {
        for (auto &I : BB) {
          auto *CB = dyn_cast<CallBase>(&I);
          if (!CB) continue;

          Function *Callee = CB->getCalledFunction();
          if (!Callee) continue;
          if (Callee->isDeclaration()) continue;
          if (idx.find(Callee->getName().str()) == idx.end()) continue;

          json::Object edge;
          edge["caller"] = F.getName().str();
          edge["callee"] = Callee->getName().str();
          edge["caller_idx"] = idx[F.getName().str()];
          edge["callee_idx"] = idx[Callee->getName().str()];
          edge["loop_depth"] = 0; //(int64_t)callLoopDepth(&I, LI);
          edge["is_direct"] = CB->isIndirectCall() ? 0 : 1;
          edge["call_freq"] = (int64_t)1;
          edge["was_inlined"] = (int64_t)-1;
          edge["opcode"] = I.getOpcodeName();
          edges.push_back(std::move(edge));
        }
      }
    }

    json::Object root;
    root["module"] = M.getName().str();
    root["nodes"] = std::move(nodes);
    root["edges"] = std::move(edges);

    std::string outPath = (M.getName() + "_callgraph.json").str();
    std::replace(outPath.begin(), outPath.end(), '/', '_');

    std::error_code EC;
    raw_fd_ostream OS(outPath, EC, sys::fs::OF_Text);
    if (!EC) {
      OS << formatv("{0:2}", json::Value(std::move(root)));
    } else {
      errs() << "[InlineGraphPass] Cannot write " << outPath << ": " << EC.message() << "\n";
    }

    return PreservedAnalyses::all();
  }

  static bool isRequired() { return true; }
};

extern "C" LLVM_ATTRIBUTE_WEAK ::llvm::PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {
    LLVM_PLUGIN_API_VERSION,
    "InlineGraphPass",
    LLVM_VERSION_STRING,
    [](PassBuilder &PB) {
      PB.registerAnalysisRegistrationCallback(
        [](ModuleAnalysisManager &MAM) {
            MAM.registerPass([] { return CallGraphAnalysis(); });
        });

      PB.registerAnalysisRegistrationCallback(
        [](FunctionAnalysisManager &FAM) {
            FAM.registerPass([] { return LoopAnalysis(); });
        });
      PB.registerPipelineParsingCallback(
        [](StringRef Name, ModulePassManager &MPM, ArrayRef<PassBuilder::PipelineElement>) {
          if (Name == "inline-graph") {
            MPM.addPass(InlineGraphPass{});
            return true;
          }
          return false;
        });
    }
  };
}

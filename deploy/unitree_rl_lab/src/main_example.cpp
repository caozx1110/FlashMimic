// Reference main.cpp for unitree_rl_lab/deploy/robots/g1_29dof/main.cpp with FlashMimic enabled.
// Key additions over upstream unitree_rl_lab main.cpp:
//   1. Explicit #include "State_FlashMimic.h" so the linker retains REGISTER_FSM(State_FlashMimic)
//      from the static controller library.
//   2. Automatic release of an active rt/lowcmd publisher (e.g. factory motion service) followed
//      by a fail-closed check (exit(1)) to prevent two controllers from fighting the actuators.

#include "FSM/CtrlFSM.h"
#include "FSM/State_FixStand.h"
#include "FSM/State_Passive.h"
#include "FSM/State_RLBase.h"
#include "State_FlashMimic.h"
#include "State_Mimic.h"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <unistd.h>

std::unique_ptr<LowCmd_t> FSMState::lowcmd = nullptr;
std::shared_ptr<LowState_t> FSMState::lowstate = nullptr;
std::shared_ptr<Keyboard> FSMState::keyboard = std::make_shared<Keyboard>();

void init_fsm_state()
{
    {
        auto lowcmd_sub = std::make_shared<unitree::robot::g1::subscription::LowCmd>();
        usleep(200 * 1000);
        if (!lowcmd_sub->isTimeout()) {
            spdlog::warn(
                "Detected active rt/lowcmd publisher (likely factory motion service); "
                "calling shutdown() to release it...");
            unitree::robot::go2::shutdown();
            usleep(500 * 1000);
            auto lowcmd_recheck = std::make_shared<unitree::robot::g1::subscription::LowCmd>();
            usleep(500 * 1000);
            if (!lowcmd_recheck->isTimeout()) {
                spdlog::critical(
                    "Another process is STILL publishing rt/lowcmd after shutdown()! "
                    "Refusing to fight motors. Stop any existing g1_ctrl first.");
                std::exit(1);
            }
            spdlog::info("rt/lowcmd channel is now clear.");
        }
    }
    FSMState::lowcmd = std::make_unique<LowCmd_t>();
    FSMState::lowstate = std::make_shared<LowState_t>();
    spdlog::info("Waiting for connection to robot...");
    FSMState::lowstate->wait_for_connection();
    spdlog::info("Connected to robot.");
}

int main(int argc, char** argv)
{
    auto vm = param::helper(argc, argv);

    std::cout << " --- Unitree Robotics --- \n";
    std::cout << "     G1-29dof Controller \n";

    unitree::robot::ChannelFactory::Instance()->Init(0, vm["network"].as<std::string>());

    init_fsm_state();

    FSMState::lowcmd->msg_.mode_machine() = 5;  // G1 29-DoF
    if (!FSMState::lowcmd->check_mode_machine(FSMState::lowstate)) {
        spdlog::critical("Unmatched robot type (expected mode_machine=5 for G1 29-DoF).");
        return -1;
    }

    auto fsm = std::make_unique<CtrlFSM>(param::config["FSM"]);
    fsm->start();

    std::cout << "Press [L2 + Up] to enter FixStand mode.\n";
    std::cout << "Then press [R1 + X] to enter Velocity mode before triggering FlashMimic states.\n";

    while (true) {
        sleep(1);
    }
    return 0;
}

"""Enable detailed stage-entry traces for the matched training benchmark."""
from core.arch.entry_advisor import EntryAdvisor, exit_values


def install(system, mode):
    return system.enable_stage_entry(mode, trace=True)

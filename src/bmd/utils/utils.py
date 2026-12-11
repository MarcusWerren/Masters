import os
import torch


##############################################################
# MARK: Path resolution functions
##############################################################
# def get_project_root() -> str:
#     current_file_dir = os.path.dirname(os.path.abspath(__file__))
#     project_root = os.path.dirname(current_file_dir)    
#     return project_root
def get_project_root() -> str:
    current_file_dir = os.path.dirname(os.path.abspath(__file__))
    # Go up three directories: utils -> bmd -> src -> BMD (project root)
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_file_dir)))
    return project_root

def resolve_project_path(*path_parts: str) -> str:
    project_root = get_project_root()
    return os.path.join(project_root, *path_parts)

def resolve_src_path(*path_parts: str) -> str:
    return resolve_project_path('src', *path_parts)

def resolve_datasets_path(*path_parts: str) -> str:
    return resolve_project_path('datasets', *path_parts)

def resolve_experiments_path(*path_parts: str) -> str:
    return resolve_project_path('results', *path_parts)

def resolve_results_path(*path_parts: str) -> str:
    return resolve_project_path('results', *path_parts)

def resolve_analytics_path(*path_parts: str) -> str:
    return resolve_project_path('analytics', *path_parts)

##############################################################
# MARK: Get Device
##############################################################
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")
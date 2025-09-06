from .utils.save_load import save_model, load_model

model_name, model_obj, features = load_model('arrivals')
print(type(model_obj))
print(model_obj.keys() if isinstance(model_obj, dict) else model_obj)

import typing

import h5py
import numpy as np
import pint

if typing.TYPE_CHECKING:
    from pathlib import Path


def _encode_array(array):
    """Separate supported values into HDF5 data and metadata."""
    attrs = {}
    if array is None:
        array = np.array([])
        attrs['array_type'] = 'None'
    elif isinstance(array, pint.Quantity):
        attrs['units'] = format(array.units, 'D')
        attrs['array_type'] = 'pint'
        array = array.magnitude

    return array, attrs


def _load_array(dataset):
    """Decode a complete dataset using the shared rules for stored values."""
    if dataset.attrs.get('array_type') == 'None':
        return None
    value = dataset[()]
    if 'units' in dataset.attrs:
        ureg = pint.get_application_registry()
        return ureg.Quantity(value, dataset.attrs['units'])
    if isinstance(value, bytes):
        value = value.decode('utf-8')
    return value


def _read_object(obj):
    if isinstance(obj, h5py.Group):
        return Group(obj.id)
    if isinstance(obj, h5py.Dataset):
        return _load_array(obj)
    return obj


class _SerializationMixin:
    def __setitem__(self, name, value):
        if isinstance(value, dict):
            self.create_group(name).save_dict(value)
        elif value is None:
            self._write_array(name, value)
        else:
            # Preserve h5py's handling of links, datatypes and ordinary data.
            super().__setitem__(name, value)

    def create_dataset(self, name, shape=None, dtype=None, data=None, **kwargs):
        if data is None:
            # In this API, omitted data means an uninitialized or null dataset.
            return super().create_dataset(name, shape=shape, dtype=dtype, **kwargs)
        return self._write_array(name, data, shape=shape, dtype=dtype, **kwargs)

    def _write_array(self, name, array, **kwargs):
        data, attrs = _encode_array(array)
        dataset = super().create_dataset(name, data=data, **kwargs)
        dataset.attrs.update(attrs)
        return dataset

    def save_array(self, name, array, overwrite=False, compressed=False):
        """Save a supported value, optionally replacing an existing entry."""
        if name in self:
            if not overwrite:
                raise ValueError(f'{name} already exists')
            del self[name]
        self._write_array(name, array, compression='gzip' if compressed else None)

    def save_dict(self, data_dict, overwrite=False, compressed=False):
        """Merge a dictionary into this group using the shared storage rules."""
        for key, value in data_dict.items():
            if isinstance(value, dict):
                if key not in self:
                    sub_group = self.create_group(key)
                else:
                    if self.get(key, getclass=True) is not h5py.Group:
                        raise ValueError(f'{key} already exists and is not a group')
                    sub_group = self[key]
                sub_group.save_dict(value, overwrite=overwrite, compressed=compressed)
            else:
                self.save_array(key, value, overwrite=overwrite, compressed=compressed)

    def load_dict(self):
        """Load this entire group as a dictionary."""
        data_dict = {}
        for key, value in self.items():
            data_dict[key] = value.load_dict() if isinstance(value, Group) else value
        return data_dict

    def __getitem__(self, name):
        return _read_object(super().__getitem__(name))

    def create_group(self, name, track_order=None, **kwargs):
        group = super().create_group(name, track_order=track_order, **kwargs)
        return Group(group.id)

    def get(self, name, default=None, getclass=False, getlink=False, **kwargs):
        obj = super().get(name, default=default, getclass=getclass, getlink=getlink, **kwargs)
        return default if obj is default else _read_object(obj)


class Group(_SerializationMixin, h5py.Group):
    """An h5py group supporting assignment of dictionaries, quantities and None.

    Dataset lookup loads the complete value, restoring units, strings and None.
    Groups obtained through indexing, get, create_group and require_group support
    extended assignment. Use load_dict to load an entire group as a dictionary.
    h5py's parent/file properties may still return ordinary h5py objects.
    """


class File(_SerializationMixin, h5py.File):
    """An h5py file with the same serialization support as Group.

    Assignment creates a new entry and fails if its name is already in use.
    Dataset lookup loads the complete value and restores its units if present.
    create_dataset and require_dataset still return ordinary h5py datasets.
    """


def _as_group(group):
    """Adapt an ordinary h5py group to the shared serialization interface."""
    return group if isinstance(group, _SerializationMixin) else Group(group.id)


def save_array(group: h5py.Group, name: str, array, overwrite=False, compressed=False):
    """Save an array to an HDF5 group.

    Supports saving pint.Quantity objects with units.

    Parameters
    ----------
    group : h5py.Group
        The group to which to save the array.
    name : str
        Name of the array in the group.
    array : np.ndarray or similar
        Array to save.
    overwrite : bool, optional
        Whether to overwrite existing data, by default False
    compressed : bool, optional
        Whether to compress the saved array, by default False

    """
    _as_group(group).save_array(name, array, overwrite=overwrite, compressed=compressed)


def save_dict(group: 'h5py.Group | str | Path', data_dict: dict, overwrite=False, compressed=False):
    """Save a dictionary to an HDF5 group.

    Parameters
    ----------
    group : h5py.Group | str | Path
        The group to which to save the dictionary.
        If a string or Path, it will be opened as a file.
    data_dict : dict
        A dictionary to save.
    overwrite : bool, optional
        Whether to overwrite existing data, by default False
    compressed : bool, optional
        Whether to compress the saved data, by default False

    """
    if not isinstance(group, h5py.Group):
        with h5py.File(group, 'a') as file:
            _as_group(file).save_dict(data_dict, overwrite=overwrite, compressed=compressed)
        return

    _as_group(group).save_dict(data_dict, overwrite=overwrite, compressed=compressed)


def load_array(group: h5py.Group, name: str):
    """Loads an array entry from an HDF5 group.

    Parameters
    ----------
    group : h5py.Group
        the group to load the array from
    name : str
        the name of the array

    Returns
    -------
    np.ndarray or pint.Quantity
        the loaded array, with units if available
    """
    return _as_group(group)[name]


def load_dict(group: 'h5py.Group | str | Path') -> dict:
    """Load a dictionary from an HDF5 group.

    Parameters
    ----------
    group : h5py.Group | str | Path
        The group to load the dictionary from.
        If a string or Path, it will be opened as a file.

    Returns
    -------
    dict
        dictionary with the loaded data
    """
    if not isinstance(group, h5py.Group):
        with h5py.File(group, 'r') as file:
            return _as_group(file).load_dict()

    return _as_group(group).load_dict()
